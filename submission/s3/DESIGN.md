# DESIGN · Phân loại ảnh kiện hàng LogiX-VN ở quy mô 100×

## 1. Ứng dụng và tải

Các trạm phân loại gửi ảnh crop từ camera để nhận nhãn kiện và điều khiển cửa gạt. Mình giả định 300 trạm × 10 kiện/giây vào giờ cao điểm 18–21h, tức 3.000 request/giây; trung bình ngày bằng một phần ba vì hàng dồn vào sóng tối. SLO p95 là 200 ms để trả nhãn trước khi kiện tới cửa gạt.

## 2. Nút thắt

Ingest giải mã/crop ảnh thiên về CPU, classifier chạy inference trên GPU, còn writer chờ ghi DB nên thiên về I/O; GPU là tầng tốn chi phí nhất. S1 đo T4 đạt **12.785 ảnh/giây** ở batch 256. S2 W1 chỉ đạt 2,37× với 8 process (Amdahl s ≈ 0,31), nên tiền xử lý Python scale bằng replica thay vì trông chờ threads.

## 3. Sizing

Dùng `replicas = ceil(λ × share / (X × ρ))`, với share = 1: ingest cần `ceil(3000/(300×0,7)) = 15`, classifier cần `ceil(3000/(12785×0,6)) = 1`, writer cần `ceil(3000/(500×0,7)) = 9` replica. GPU thứ hai chạy 17:30–21:30 làm N+1 dự phòng; nếu GPU chính hỏng, GPU còn lại vẫn đủ tải, còn nếu chỉ có một GPU thì mất GPU đồng nghĩa mất toàn bộ năng lực inference.

Little: `L = 3000 × 0,15 = 450` request trong tầng classifier. S1 đo `T_cold = 0,29 s` cho cold path model trong process benchmark (tạo model, load weights, prepare/compile và batch đầu); pod mới còn phải pull image, khởi tạo CUDA và warm-up. Mình giả định pod cold start khoảng 20 s, nên headroom là `3000 × 20 = 60.000` ảnh và đặt sẵn GPU dự phòng trước giờ cao điểm; 20 s là giả định triển khai, không phải số S1 đo.

## 4. Kiến trúc

```text
Camera → ingest-preprocess (Deployment/HPA CPU) → hàng đợi
       → classifier-gpu (Deployment/Service/KEDA queue) → result-writer → DB định tuyến
```

Scale GPU theo queue depth, không theo CPU: replay S2 cho CPU/HPA p95 chờ 135 s, trong khi queue policy là 1 s với `T_cold` mới. Ingest scale theo CPU; writer scale theo backlog ghi.

## 5. GPU

Chọn T4, một GPU mỗi replica, dedicated để latency ổn định. T4 không hỗ trợ MIG; time-slicing có thể làm latency dao động khi workload khác tranh GPU. Mình giả định cụm riêng; nếu chia sẻ, Kueue giữ quota một T4 cho dịch vụ và cho phép thêm một T4 giờ peak, workload batch dùng quota dư.

## 6. Manifest

`manifests/classifier-gpu.yaml` có Deployment, Service, KEDA; `manifests/ingest-preprocess.yaml` có Deployment và HPA. `/ready` chỉ trả 200 sau khi model đã load và warm-up batch xong, tránh route ảnh vào pod trong cold start.

## 7. Khi nó hỏng

Nếu sóng tối đến nhanh hơn pod cold start giả định 20 s, theo dõi queue depth và p95 wait >200 ms trong một phút; scale theo queue và giữ GPU dự phòng Ready từ 17:30. `T_cold = 0,29 s` là số đo model trong process benchmark, không bao gồm pull image/khởi tạo CUDA của pod.

Nếu firmware camera đổi màu hoặc kích thước crop, theo dõi phân phối nhãn từng trạm và tỷ lệ confidence thấp, chuyển trạm đó sang phân loại thủ công rồi rollback profile. Nếu một pod ingest bị dồn tải, phát hiện bằng in-flight/p95 lệch trên 2× median, sau đó shard theo parcel ID bằng stable hash và để HPA tăng replica.

## 8. Chi phí

Một GPU chạy cả ngày là 24 GPU-giờ; GPU dự phòng chạy thêm 4 giờ (17:30–21:30), tổng **28 GPU-giờ/ngày**. Với giá 0,35 USD/giờ, chi phí là **9,80 USD/ngày**; ở trung bình 1.000 req/s (86,4 triệu/ngày), khoảng **0,00011 USD/1.000 request**.

Rẻ hơn là tắt GPU dự phòng hoặc dùng spot ngoài giờ peak; đổi lại có thể chịu cold start khoảng 20 s theo giả định pod hoặc bị thu hồi spot. Vì vậy cách này giảm mức sẵn sàng khi có sự cố.
