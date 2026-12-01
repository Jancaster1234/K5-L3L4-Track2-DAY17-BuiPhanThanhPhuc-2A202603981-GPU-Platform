# OPTIMISE · Các lượt tối ưu S1

Số liệu dưới đây lấy từ `results/s1/bench_*.json` và các profile summary tương ứng. Mỗi lượt được chạy trên Tesla T4; ảnh/seed giữ nguyên theo benchmark.

## baseline

- **Nút thắt:** profile ghi 5,8 ms chờ dữ liệu và 16,7 ms tính mỗi step. Phần tính lâu gần gấp ba thời gian chờ, nên train bị giới hạn chủ yếu bởi tính toán, không phải DataLoader.
- **Đổi gì:** chưa tối ưu; dùng batch 16 và `num_workers=0` làm mốc.
- **Số trước/sau:** mốc ban đầu là 771 ảnh/s train, 1.920 ảnh/s inference, p95 inference 3,53 ms.
- **Vì sao:** cần baseline để biết thay đổi nào tác động thật. Profile cho thấy giảm thời gian chờ dữ liệu thôi sẽ khó tăng tốc train nhiều khi compute vẫn chiếm phần lớn step.

## gpu-preproc

- **Nút thắt:** có khoảng 5,8 ms chờ dữ liệu, nhưng compute đã mất 16,7 ms/step. Với batch 16 và model ảnh nhỏ, từng kernel chạy ít việc; overhead launch/điều phối kernel chiếm tỷ trọng đáng kể nên GPU chưa được tận dụng tốt.
- **Đổi gì:** chuyển resize/normalize sang GPU và đặt `num_workers=2`. Lưu ý commit này gộp cả `workers2`, nên không tách riêng được tác động của hai thay đổi.
- **Số trước/sau:** chờ dữ liệu giảm 5,8 → 1,9 ms/step, nhưng train chỉ từ 771 lên 777 ảnh/s (1,01×). Inference tăng từ 1.920 lên 2.622 ảnh/s; p95 từ 3,53 lên 4,55 ms.
- **Vì sao:** train vốn không bị chặn chính bởi DataLoader; đưa tiền xử lý sang GPU chỉ chuyển phần việc, không giảm phần tính toán của ResNet. Số đo cho thấy bước này gần như không giúp train, dù giảm được thời gian chờ dữ liệu.

## infer-batch256

- **Nút thắt:** inference batch 16 tạo nhiều lượt chạy nhỏ, chưa khai thác hết khả năng xử lý song song của T4.
- **Đổi gì:** tăng batch inference lên 256.
- **Số trước/sau:** inference tăng 2.622 → 6.744 ảnh/s; so với baseline là 3,5×. p95 tăng 4,55 → 27,25 ms; vẫn thấp hơn SLO 200 ms.
- **Vì sao:** batch lớn tăng throughput nhưng mỗi batch mất lâu hơn và phải gom ảnh trước khi chạy. Với SLO hiện tại, độ trễ này vẫn còn dư địa; nếu SLO chặt hơn thì cần giảm batch hoặc giới hạn thời gian chờ gom batch.

## amp

- **Nút thắt:** inference batch 256 đã tăng throughput, nhưng phép tính vẫn còn có thể chạy nhanh hơn trên T4.
- **Đổi gì:** bật autocast fp16 và GradScaler cho train; inference dùng model half precision.
- **Số trước/sau:** inference tăng 6.744 → 12.426 ảnh/s, khoảng 1,84×; p95 giảm 27,25 → 8,86 ms. Train tăng 766 → 890 ảnh/s.
- **Vì sao:** T4 có Tensor Core hỗ trợ fp16, và STACK ghi nhận pipeline dùng autocast fp16 cùng channels-last. Đoạn này tận dụng phần cứng đó; agreement inference vẫn đạt 0,999 nên sai khác số học rất nhỏ.

## train-batch128

- **Nút thắt:** train vẫn chạy batch 16, nên mỗi step xử lý ít ảnh so với phần chi phí cố định của một lượt forward/backward và launch kernel.
- **Đổi gì:** tăng batch train từ 16 lên 128; các thiết lập tối ưu trước đó được giữ lại.
- **Số trước/sau:** train tăng từ baseline 771 lên 4.792 ảnh/s, tức 6,2×; so với tag `amp` là 890 ảnh/s thì tăng khoảng 5,4×. Loss tail giảm từ 1,921 xuống 1,727.
- **Vì sao:** mỗi step xử lý nhiều ảnh hơn nên chi phí cố định được chia cho nhiều ảnh; benchmark hoàn thành 10.000 ảnh trong 79 step thay vì 625. Loss thấp hơn là kết quả của lượt chạy này, không phải đảm bảo batch lớn luôn cải thiện loss; batch thay đổi số lần cập nhật và độ nhiễu gradient.

## Kết luận

Mình export `train-batch128`: đây là tag có train throughput cao nhất trong các lượt đã đo, inference đạt 12.785 ảnh/s, p95 8,65 ms và agreement 0,9995. Loss tail 1,727 cũng thấp hơn baseline 1,921.

`T_cold = 0,29 s` trong `results/s1.json` là cold path của benchmark trong process Python đã chạy: tạo model, load weights, chuẩn bị inference (gồm compile nếu bật) và chạy batch đầu tiên. Nó không tính thời gian tạo pod, pull container image hay khởi tạo hạ tầng GPU.
