# OPTIMISE · Các lượt tối ưu S1

Số liệu lấy từ benchmark và profile summary trong `results/s1/`, chạy trên Tesla T4 với cùng dataset và seed. Mỗi tag chỉ thay đổi một thứ so với tag ngay trước đó.

## baseline

- **Nút thắt:** chờ dữ liệu 5,8 ms, tính 16,7 ms mỗi step. Phần tính lâu gần ba lần phần chờ, nên train chủ yếu bị giới hạn bởi compute.
- **Đổi gì:** mốc ban đầu, batch 16 và `num_workers=0`.
- **Số đo:** train 771 ảnh/s, infer 1.920 ảnh/s, p95 infer 3,53 ms.
- **Vì sao:** dùng làm mốc để so các thay đổi sau.

## workers2

- **Nút thắt:** baseline có 5,8 ms chờ dữ liệu mỗi step.
- **Đổi gì:** tăng `num_workers` từ 0 lên 2.
- **Số trước/sau:** train 771 → 723 ảnh/s; infer 1.920 → 1.053 ảnh/s; p95 infer 14,5 ms; chờ/tính còn 1,6/23,7 ms.
- **Vì sao:** thời gian chờ giảm, nhưng hai worker tốn thêm CPU và điều phối trên Colab có 2 vCPU. Với workload nhỏ, lợi ích nạp dữ liệu không bù được overhead; throughput thực tế còn giảm.

## gpu-preproc

- **Nút thắt:** worker đã giảm thời gian chờ, nhưng phần chuẩn bị ảnh trên CPU vẫn tốn công.
- **Đổi gì:** chuyển resize và normalize sang GPU.
- **Số trước/sau:** so với `workers2`, train 723 → 777 ảnh/s; infer 1.053 → 2.622 ảnh/s, tăng khoảng 2,5×; p95 infer 4,55 ms. Chờ dữ liệu ở tag này là 1,9 ms, tính 29,0 ms/step.
- **Vì sao:** inference hưởng lợi rõ vì tiền xử lý ảnh nằm ngay trên GPU cùng model. Train chỉ tăng nhẹ do vốn đã thiên về compute; đưa thêm việc lên GPU không làm phần tính ResNet ngắn đi.

## infer-batch256

- **Nút thắt:** inference batch nhỏ chưa tận dụng tốt năng lực xử lý song song của T4.
- **Đổi gì:** tăng batch inference lên 256.
- **Số trước/sau:** infer 2.622 → 6.744 ảnh/s (3,5× so baseline); p95 tăng 4,55 → 27,25 ms. Mức này vẫn trong SLO 200 ms.
- **Vì sao:** batch lớn tăng lượng ảnh xử lý mỗi lượt nhưng mỗi lượt mất lâu hơn. Đánh đổi throughput lấy latency vẫn chấp nhận được với SLO hiện tại.

## amp

- **Nút thắt:** phép tính inference batch 256 còn có thể chạy nhanh hơn trên T4.
- **Đổi gì:** bật autocast fp16 và GradScaler cho train; inference dùng half precision.
- **Số trước/sau:** infer 6.744 → 12.426 ảnh/s; p95 27,25 → 8,86 ms. Train 766 → 890 ảnh/s.
- **Vì sao:** T4 có Tensor Core hỗ trợ fp16; `STACK.md` ghi rõ pipeline dùng autocast fp16 trên T4 sm_75. Agreement inference vẫn đạt 0,999.

## channels-last

- **Nút thắt:** layout dữ liệu chưa khớp tốt với đường convolution tối ưu của cuDNN.
- **Đổi gì:** chuyển model và tensor sang `channels_last`.
- **Số trước/sau:** train 890 → 912 ảnh/s; infer 12.426 → 11.943 ảnh/s; p95 8,55 ms; chờ/tính 1,4/20,1 ms.
- **Vì sao:** layout này có thể giúp convolution fp16, nhưng train chỉ nhích lên; inference giảm khoảng 4%, mức nhỏ hơn nhiễu giữa các lượt chạy đơn lẻ trên Colab nên chưa đủ để kết luận channels-last làm chậm inference.

## no-item-sync

- **Nút thắt:** đồng bộ GPU với CPU khi lấy loss từng step có thể làm CPU chờ GPU.
- **Đổi gì:** bỏ đồng bộ/lấy scalar loss từng item; giữ tensor trên GPU và gom về sau.
- **Số trước/sau:** train 912 → 1.028 ảnh/s; infer 11.943 → 7.687 ảnh/s; p95 17,8 ms; chờ/tính 1,4/20,6 ms.
- **Vì sao:** bỏ đồng bộ ở mỗi step giúp train xếp công việc GPU liên tục hơn, tăng khoảng 13%. Hàm inference không đổi; mức giảm infer và p95 cao hơn ở lượt này là nhiễu đo, không thể quy cho thay đổi train. Trên Colab dùng chung, chênh lệch dưới khoảng 30–40% giữa hai lượt đơn lẻ chưa đủ để kết luận.

## train-batch128

- **Nút thắt:** batch train 16 xử lý ít ảnh mỗi step, chưa chia đều chi phí forward/backward và launch kernel.
- **Đổi gì:** tăng batch train từ 16 lên 128.
- **Số trước/sau:** so với tag ngay trước `no-item-sync`, train tăng 1.028 → 4.792 ảnh/s (**4,66×**); so với baseline là 6,2×. Loss tail giảm 1,921 → 1,727. Infer đạt 12.785 ảnh/s, p95 8,65 ms.
- **Vì sao:** mỗi step xử lý gấp tám lần ảnh, còn số step mỗi epoch giảm từ 625 xuống 79. Loss thấp hơn là kết quả quan sát được ở lượt này; batch lớn cũng đổi số lần cập nhật và nhiễu gradient nên không khẳng định lúc nào cũng làm loss tốt hơn.

## compile

- **Nút thắt:** thử giảm overhead inference còn lại bằng cách compile model.
- **Đổi gì:** bật `torch.compile` cho inference.
- **Số trước/sau:** so với `train-batch128`, train 4.792 → 4.755 ảnh/s, infer 12.785 → 8.174 ảnh/s, p95 16,5 ms; cold start tăng lên 24,2 s. Chờ/tính là 1,5/50,9 ms.
- **Vì sao:** compile làm tăng cold start rất nhiều; throughput inference lượt này cũng thấp hơn. Train giảm chưa tới 1% dù code train không đổi, nên xem là nhiễu giữa lượt đo; mức giảm infer cần được đo lặp lại trước khi kết luận compile làm chậm. Mình không export tag này vì cold start 24,2 s và kết quả infer thấp hơn ở lượt hiện tại.

## Kết luận

Mình export `train-batch128`: train đạt 4.792 ảnh/s, infer 12.785 ảnh/s, p95 8,65 ms và agreement 0,9995; loss tail 1,727 so với baseline 1,921. `T_cold = 0,29 s` trong `results/s1.json` là cold path benchmark trong process Python: tạo model, load weights, prepare/compile nếu bật và chạy batch đầu; thời gian đó không bao gồm khởi tạo pod hay pull image.


