# FINDINGS – S2

## Dự đoán và kết quả matrix

Mình chọn 8 worker theo gợi ý trong `results/local.json`. Bảng dưới so sánh dự đoán đã lưu trước khi đo với speed-up trong `results/s2/matrix.json`.

| Workload | Cách chạy | Dự đoán | Đo được |
|---|---|---:|---:|
| W1 route cost | Threads | 1.00× | 1.01× |
| W1 route cost | Processes | 2.50× | 2.69× |
| W1 route cost | Async | 1.00× | 1.03× |
| W2 checksum | Threads | 4.00× | 6.32× |
| W2 checksum | Processes | 4.00× | 1.93× |
| W2 checksum | Async | 1.00× | 0.99× |
| W3 remote call | Threads | 7.00× | 8.24× |
| W3 remote call | Processes | 5.00× | 6.03× |
| W3 remote call | Async | 7.00× | 7.93× |

Mình dự đoán W2 processes ngang threads, nhưng kết quả thấp hơn nhiều: 1.93× so với 6.32×. Một task checksum chỉ mất khoảng 0.08 giây. Với thời gian ngắn như vậy, tạo tám process bằng `spawn` và import lại module tốn đáng kể so với phần việc được chia ra. Threads không phải khởi động interpreter con. Còn `hashlib.update` xử lý khối lớn thì nhả GIL, nên các thread vẫn có thể hash đồng thời.

Ở W2 threads, mình đoán 4× vì nghĩ băng thông bộ nhớ sẽ sớm giới hạn tốc độ. Nhưng `_BLOCK` 1 MB được tạo một lần rồi dùng đi dùng lại, nên dữ liệu có thể nằm trong cache thay vì liên tục phải đọc từ RAM. Kết hợp với việc `hashlib` nhả GIL, threads chạy nhanh hơn dự đoán, đạt 6.32×. Điều này chỉ cho thấy RAM chưa phải nút thắt rõ rệt trong phép đo này.

W3 threads đạt 8.24×, cao hơn mức 8 worker. Thời gian tuần tự là 7.31 giây cho 96 task, tức khoảng 76.2 ms mỗi task, trong khi server chỉ chờ 60 ms. Phần chênh là overhead như mở kết nối và điều phối request. Khi chạy nhiều request cùng lúc, overhead này không còn phải cộng nối tiếp cho từng task, nên tổng thời gian có thể giảm hơn 8 lần so với baseline tuần tự. Server vẫn không xử lý mỗi request nhanh hơn 60 ms; phần speed-up thêm đến từ cách so với baseline.

W1 cũng khớp với dự đoán: threads và async gần 1× vì vòng lặp Python thuần giữ GIL, còn async không làm CPU-bound code tự chạy song song. Processes dùng được nhiều core nên nhanh hơn, nhưng startup, chia task và gom kết quả khiến nó không đạt gần 8×. Với W3, processes cũng chồng lấp được thời gian chờ, nhưng chậm hơn threads và async do overhead thêm.

## Scaling W1 với processes

Số liệu lấy từ `results/s2/scale_w1_processes.json`. Tính `s` theo công thức `s = (n/S − 1)/(n − 1)`:

| Process `n` | Speed-up `S(n)` | Hiệu suất `S(n)/n` | `s` ước tính |
|---:|---:|---:|---:|
| 1 | 1.00× | 100% | — |
| 2 | 1.55× | 78% | 0.290 |
| 4 | 2.10× | 53% | 0.302 |
| 8 | 2.37× | 30% | 0.339 |

Trung bình ba giá trị là **s ≈ 0.31**. Có thể hiểu là khoảng 31% thời gian hiệu dụng không được tăng tốc khi thêm process. Con số này không có nghĩa 31% phép tính route cost vốn bắt buộc chạy tuần tự; nó còn tính cả việc tạo pool `spawn`, phân task và lấy kết quả về. `s` tăng nhẹ khi số process tăng, nên mô hình Amdahl ở đây chỉ là ước lượng. Thêm process vẫn giúp, nhưng lợi ích giảm dần: speed-up tăng 0.55× khi đi từ 2 lên 4 process, rồi chỉ tăng 0.27× khi đi từ 4 lên 8.

## So sánh autoscaler

Mình replay hai policy với trace seed **1398** (từ `submission/student.txt`) và `T_cold = 20 s` theo fixture S1. Các số dưới đây là kết quả mô phỏng xác định trong `lab/s2/sim.py`, chưa phải lần chạy process live.

| Policy | p95 chờ | Vi phạm SLO 2 s | Worker-giây | Task-giây trễ | Cost |
|---|---:|---:|---:|---:|---:|
| CPU/HPA | 135 s | 93.99% | 217 | 110,506 | 22,318.2 |
| Queue | 4 s | 8.70% | 895 | 390 | 973.0 |

Cost được tính bằng `worker-giây + 0.2 × task-giây trễ`. Policy queue dùng nhiều worker hơn nên worker-giây tăng từ 217 lên 895, nhưng hàng đợi giảm mạnh: task-giây trễ từ 110,506 xuống 390. Tổng cost của queue thấp hơn khoảng 23 lần trong trace này. CPU/HPA phản ứng kém vì workload chủ yếu chờ I/O; worker bận vẫn chỉ dùng khoảng 15% CPU, dù hàng đợi có thể đang dài. Policy queue theo dõi backlog trực tiếp nên phù hợp hơn với workload này.

Các số autoscale phụ thuộc seed và cold start. Workspace hiện chưa có `results/s1.json` hay file `autoscale_*_sim.json`; nếu lần chạy của bạn dùng `T_cold` hoặc seed khác, cần thay bảng này bằng số trong hai file kết quả autoscale.
