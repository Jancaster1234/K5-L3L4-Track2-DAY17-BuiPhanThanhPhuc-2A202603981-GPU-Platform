# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Bui Phan Thanh Phuc
- MSSV: 2A202603981
- Lớp, email, link repo, ngày học Day17: chưa có trong thông tin hiện tại, cần điền theo LMS.
- Môi trường: S1 chạy trên Google Colab, Tesla T4, driver 580.82.07, PyTorch 2.14.1+cu130; S2 chạy trên laptop Windows, Python 3.12.
- Nguồn S1: số đo thật trên T4, không dùng fixture.

## 2. Tóm tắt cách làm

Mình profile pipeline trước, rồi lần lượt giảm chờ dữ liệu, tăng batch inference, bật fp16 và tăng batch train. Ở S2 mình so sánh threads/processes/async, đo scaling, sửa phần spawn và replay policy theo queue. S3 dùng bài toán phân loại ảnh kiện hàng để tính tải, sizing, failure mode và chi phí.

## 3. Kết quả và bằng chứng

### S1 — GPU

Bằng chứng môi trường ở [STACK.md](../../submission/s1/STACK.md); phân tích từng tag ở [OPTIMISE.md](../../submission/s1/OPTIMISE.md). Các benchmark/profile gồm `baseline`, `gpu-preproc`, `infer-batch256`, `amp`, `train-batch128` trong `results/s1/`; tag export là `train-batch128`, xem [s1.json](../../results/s1.json). Kết quả cuối: train 4.792 ảnh/s, inference 12.785 ảnh/s, p95 8,65 ms.

### S2 — Cụm worker

Dự đoán trước matrix được lưu trong [predictions.yaml](../../submission/s2/predictions.yaml), commit `a0d80b5` lúc 23:52. [FINDINGS.md](../../submission/s2/FINDINGS.md) giải thích matrix và scaling; bằng chứng tổng ở [s2.json](../../results/s2.json), kèm matrix, scaling, shard và hai replay autoscaler trong `results/s2/`. Shard xử lý đúng 6.000/6.000 kiện, không trùng/mất, imbalance 1,02×.

### S3 — Thiết kế scale

Mình chọn phân loại ảnh kiện hàng LogiX-VN; tám mục nằm trong [DESIGN.md](../../submission/s3/DESIGN.md), số máy đọc trong [design.yaml](../../submission/s3/design.yaml), manifest ở `submission/s3/manifests/`. Sau khi cập nhật sizing mới, cần đồng bộ `design.yaml` và chạy lại checker.

## 4. Quyết định kỹ thuật

`train-batch128` đạt 4.792 ảnh/s, gấp 6,2× baseline 771 ảnh/s; loss tail là 1,727 so với 1,921. Với S2, 8 process chỉ cho W1 speed-up 2,37×, nên mình không xem tăng worker là tăng tốc tuyến tính. Một con số mình có thể giải thích là queue autoscaler: với seed 1398 và `T_cold = 0,29 s`, p95 chờ là 1 s, không vi phạm SLO, cost 315.

## 5. Khó khăn và cách xử lý

Tải CIFAR-10 trên Colab quá chậm nên mình tạo `cifar10k.npz` trên laptop rồi upload lên Colab; dữ liệu được sinh bằng cùng script và cùng seed. Ở S1, chuyển tiền xử lý sang GPU giảm chờ dữ liệu 5,8 xuống 1,9 ms/step nhưng train chỉ tăng 1,01×; mình giữ kết quả này như một bước không giúp đáng kể thay vì chỉ nhìn thay đổi code.

## 6. Tự đánh giá

Lần tự kiểm ghi trong `results/score_public.json` đạt **67/67**. Bài được nộp lúc 23:52 ở commit `a0d80b5`; phần bổ sung sau hạn nằm ở các commit mới. Mình có dùng Claude để viết/sửa code trong `lab/`, `bench_steps.sh`, `STACK.md`, manifest và bản nháp `design.yaml`; các phần phân tích còn lại mình làm theo hướng dẫn dạng câu hỏi và tự đối chiếu số với benchmark. Sau khi sửa sizing S3 cần chạy lại checker trước khi chốt.

## 7. Tài liệu tham khảo

Mình dùng hướng dẫn và mã có sẵn trong repo: `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`, `lab/s1/prepare_data.py` và `lab/s1/bench.py`. Không dùng benchmark của người khác; số liệu S1 là từ lượt chạy T4 của mình.
