# STACK · S1 trên Colab T4

Nguồn: `results/env.json` (lệnh `python run.py check env` trên Colab, cùng phiên đã chạy bench).

## Chuỗi từ phần cứng đến framework

```text
Tesla T4 · Turing · compute capability 7.5 (sm_75) · 15360 MiB      phần cứng
   │
NVIDIA driver 580.82.07  (kernel module + libcuda.so)                driver
   │   driver 580 hỗ trợ CUDA tối đa 13.0
CUDA runtime 13.0  (đóng gói sẵn trong wheel torch 2.14.1+cu130)     CUDA runtime
cuDNN 9.28.0 (92800)  · cuBLAS                                       thư viện GPU
   │
PyTorch 2.14.1+cu130 · torchvision                                   framework
   │
Python 3.13.16 · Linux 6.6.159+                                      ngôn ngữ / OS
   │
lab/s1/pipeline.py  (ResNet-18, fp16 autocast, channels_last)        ứng dụng
```

Wheel PyTorch tự mang CUDA runtime và cuDNN, nên trên máy chỉ cần driver đủ mới. Driver là
tầng duy nhất phải cài theo hệ điều hành. CUDA runtime 13.0 trong wheel chạy được vì driver
580 hỗ trợ đến CUDA 13.0.

## Câu 1 · Wheel build cho CUDA mới hơn mức driver hỗ trợ

Ví dụ: wheel `+cu132` trên driver 580 (chỉ hỗ trợ đến 13.0). Khi import, PyTorch cảnh báo
*"The NVIDIA driver on your system is too old"*, `torch.cuda.is_available()` trả `False`;
nếu vẫn gọi CUDA thì gặp *"CUDA driver version is insufficient for CUDA runtime version"*.

Lỗi nằm ở **ranh giới driver ↔ CUDA runtime**: runtime trong wheel yêu cầu API driver mới hơn
API mà `libcuda` của driver cung cấp. GPU và code Python không có lỗi. Cách sửa: nâng driver
hoặc cài wheel build cho CUDA cũ hơn (ví dụ `cu126`).

## Câu 2 · Image chỉ build cho `sm_90` chạy trên T4

`sm_90` là kiến trúc Hopper (H100). T4 là `sm_75`. Binary chỉ chứa SASS cho `sm_90` thì không
có mã máy nào chạy được trên T4. PTX chỉ được JIT sang kiến trúc **mới hơn hoặc bằng**, không
lùi về kiến trúc cũ. PyTorch sẽ cảnh báo *"Tesla T4 with CUDA capability sm_75 is not compatible
with the current PyTorch installation"*, và kernel đầu tiên báo
*"CUDA error: no kernel image is available for execution on the device"*.

Lỗi nằm ở **ranh giới kernel đã biên dịch (thư viện/framework) ↔ phần cứng**: driver và runtime
vẫn ổn, nhưng thiếu kernel cho đúng kiến trúc GPU. Cách sửa: dùng build có `sm_75` trong
`TORCH_CUDA_ARCH_LIST` (wheel chính thức của PyTorch có sẵn).

## Liên quan đến tối ưu

Capability 7.5 nghĩa là T4 có tensor core cho **fp16** nhưng không có bf16 nhanh. Vì vậy
pipeline dùng `torch.autocast(dtype=float16)` + `GradScaler` (tag `amp`) chứ không dùng bf16.
