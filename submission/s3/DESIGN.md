# DESIGN · Phân loại ảnh kiện hàng LogiX-VN ở quy mô 100×

## 1. Ứng dụng và tải

Người dùng là các trạm phân loại; camera chụp một ảnh mỗi kiện và gửi crop lên dịch vụ để nhận nhãn, sau đó hệ thống định tuyến điều khiển cửa gạt. Mình giả định có 300 trạm, mỗi trạm xử lý 10 kiện/giây vào khung cao điểm 18–21h, nên tải đỉnh là 3.000 request/giây; trung bình ngày lấy bằng một phần ba mức đỉnh vì lượng hàng dồn vào buổi tối.

SLO p95 là 200 ms: dịch vụ cần trả nhãn trước khi kiện tới cửa gạt. Luồng xử lý là camera → ingest và tiền xử lý ảnh → hàng đợi → classifier → ghi kết quả vào DB định tuyến.

## 2. Nút thắt

Ba tầng có ba kiểu tải: ingest giải mã/crop ảnh bằng Python nên thiên về CPU, classifier chạy inference trên GPU, còn writer chờ ghi vào DB nên thiên về I/O. Classifier là tầng đắt nhất vì mỗi replica cần một T4; theo số S1, một T4 xử lý khoảng 2.500 ảnh/giây ở batch 256.

S2 cho thấy W1 Python thuần chỉ đạt 2,37× với 8 process, hiệu suất còn 30% và Amdahl `s` khoảng 0,31. Vì vậy ingest nên tăng bằng nhiều replica/process, không trông chờ threads làm phần Python thuần nhanh lên.

## 3. Sizing

Mình dùng `replicas = ceil(λ × share / (X × ρ))` và giả định cả ba tầng nhận toàn bộ tải (`share = 1`). Ở peak cần 15 ingest replica (`ceil(3000/(300×0,7))`), 2 GPU replica (`ceil(3000/(2500×0,6))`) và 9 writer replica (`ceil(3000/(500×0,7))`).

Theo Little, classifier có khoảng `L = λW = 3000 × 0,15 = 450` request đang xử lý hoặc chờ trong tầng này. Nếu phải đợi một GPU mới sẵn sàng trong 20 giây cold start, lượng ảnh có thể dồn lại là `3000 × 20 = 60.000`; vì thế mình sẽ giữ replica GPU thứ hai ở trạng thái Ready trước sóng tối, thay vì chờ hàng đợi tăng rồi mới khởi động nó.

## 4. Kiến trúc

```text
Camera
  → ingest-preprocess (Deployment, HPA theo CPU)
  → hàng đợi ảnh
  → classifier-gpu (Deployment + Service, KEDA theo queue depth)
  → result-writer (Deployment, scale theo hàng đợi ghi)
  → DB định tuyến / cửa gạt
```

Tách mỗi tầng thành Deployment để scale riêng theo nút thắt của nó. Không scale GPU theo CPU: trong replay S2, policy CPU có p95 chờ 135 giây, còn policy theo queue là 4 giây; backlog cho biết nhu cầu inference trực tiếp hơn mức CPU của worker I/O-bound.

## 5. GPU

Mình chọn T4, một GPU cho mỗi classifier replica và dùng dedicated, để giữ latency ổn định khi gom batch. T4 không hỗ trợ MIG; time-slicing có thể tăng mức sử dụng GPU nhưng nhiều workload tranh GPU sẽ làm thời gian inference biến động, nên không hợp SLO p95 200 ms.

Thiết kế hiện giả định cụm GPU dành riêng cho dịch vụ này. Nếu phải chia sẻ cụm với team khác, mình sẽ khai báo quota Kueue cho LogiX đủ một T4 chạy nền và cho phép mượn thêm một T4 vào giờ cao điểm; workload batch không khẩn cấp nên dùng quota còn dư hoặc hàng đợi thấp hơn.

## 6. Manifest

Trong `manifests/` có `classifier-gpu.yaml` (Deployment, Service và KEDA ScaledObject) cùng `ingest-preprocess.yaml` (Deployment và HPA). Classifier chỉ báo Ready khi model đã load và batch warm-up chạy xong; như vậy Service/KEDA không gửi ảnh vào pod trong khoảng cold start khi pod đã chạy nhưng chưa thể inference.

## 7. Khi nó hỏng

Nếu sóng tối tăng nhanh hơn 20 giây cold start, queue depth tăng và p95 wait vượt 200 ms liên tục một phút; mình sẽ scale theo queue và lên lịch giữ replica GPU thứ hai ở Ready từ trước khung 17:30–21:30. Đây là hai GPU tổng ở peak theo sizing, không cộng thêm GPU thứ ba. Nếu mất một GPU lúc peak, GPU còn lại chỉ xử lý tối đa khoảng 2.500 ảnh/giây, thấp hơn tải 3.000 request/giây; mình chấp nhận rủi ro này để giữ chi phí, đồng thời sẽ giữ backlog trong queue và chuyển bớt sang phân loại thủ công nếu hàng chờ vượt ngưỡng. Nếu cần chịu được lỗi một GPU mà vẫn đáp ứng tải peak, cần GPU thứ ba trong khung cao điểm.

Nếu firmware camera đổi màu hoặc kích thước crop, model có thể âm thầm đoán lệch; mình sẽ theo dõi phân phối nhãn theo từng trạm và tỷ lệ dự đoán confidence thấp, rồi chuyển trạm lỗi sang làn phân loại thủ công và rollback cấu hình camera. Nếu một pod tiền xử lý bị dồn tải, mình sẽ phát hiện qua in-flight và p95 của pod cao hơn hai lần median; sau đó chia theo parcel ID bằng stable hash thay vì dồn theo station, đồng thời để HPA tăng replica theo CPU.

## 8. Chi phí

Theo giả định giá T4 là 0,35 USD/giờ, giữ một GPU cả ngày tốn 24 GPU-giờ/ngày; chạy GPU thứ hai thêm 4 giờ cao điểm (17:30–21:30) đưa tổng lên 28 GPU-giờ/ngày. Mức peak đó tốn `28 × 0,35 = 9,80 USD/ngày`; với trung bình 1.000 request/giây, tương đương 86,4 triệu request/ngày hay khoảng **0,00011 USD cho mỗi 1.000 request**.

Cách giảm chi phí là tắt GPU thứ hai ngoài khung cao điểm hoặc dùng spot cho replica tăng thêm. Đổi lại, bật lại máy có thể mất khoảng 20 giây cold start, còn spot có thể bị thu hồi giữa lúc đang phục vụ; vì vậy mình chỉ dùng các cách này nếu giữ được một replica sẵn sàng và queue có đủ headroom.

