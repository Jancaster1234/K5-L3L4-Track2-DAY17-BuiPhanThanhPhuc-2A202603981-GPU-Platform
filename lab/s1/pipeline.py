"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.resnet import BasicBlock, ResNet

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 128         # fewer, fuller steps; loss after 1 epoch checked against the 1.15x guard
INFER_BATCH = 256        # batch 16 leaves the GPU mostly idle between kernel launches
NUM_WORKERS = 2          # Colab/Kaggle give ~2 vCPU: overlap PIL work with GPU compute
AMP = True               # fp16 on CUDA: T4 tensor cores only kick in for fp16 (no bf16 on sm_75)
CHANNELS_LAST = True     # NHWC: the layout fp16 tensor-core convolutions in cuDNN prefer
COMPILE = True           # torch.compile for inference only (compiling train would count in epoch time)
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    """Raw uint8 32x32x3 crops. No PIL, no float conversion on the CPU: the GPU does that."""

    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"])            # (N, 32, 32, 3) uint8
        self.y = torch.from_numpy(d[f"y_{split}"]).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class ParcelResNet(ResNet):
    """torchvision ResNet-18 + on-GPU preprocessing.

    Same parameters and state_dict keys as torchvision.models.resnet18, so the frozen fp32
    reference loads our checkpoint unchanged. uint8 NHWC input is resized (bilinear, half-pixel
    centres like PIL BILINEAR) and normalised on the device; float NCHW input is passed
    through untouched.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)
        # (x/255 - mean)/std == (x - 255*mean) / (255*std); not saved in the state_dict
        self.register_buffer("pix_mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255, persistent=False)
        self.register_buffer("pix_std", torch.tensor(STD).view(1, 3, 1, 1) * 255, persistent=False)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 3, 1, 2).float()                    # NHWC uint8 -> NCHW float (0..255)
        if x.shape[-1] != IMAGE_SIZE or x.shape[-2] != IMAGE_SIZE:
            # PIL resizes horizontally, then vertically, rounding half-up to uint8 after each
            # pass. Doing the same keeps the input bit-identical to the fp32 reference.
            x = F.interpolate(x, size=(x.shape[-2], IMAGE_SIZE), mode="bilinear", align_corners=False)
            x = x.add_(0.5).floor_().clamp_(0, 255)
            x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
            x = x.add_(0.5).floor_().clamp_(0, 255)
        x = (x - self.pix_mean.float()) / self.pix_std.float()
        x = x.to(self.conv1.weight.dtype)
        if CHANNELS_LAST:
            x = x.contiguous(memory_format=torch.channels_last)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = self.preprocess(x)
        return super().forward(x)


def build_model() -> torch.nn.Module:
    model = ParcelResNet(num_classes=10)
    if CHANNELS_LAST:
        model = model.to(memory_format=torch.channels_last)   # .to(device) keeps the layout
    return model


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=NUM_WORKERS)


def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH,
                                       shuffle=False, num_workers=NUM_WORKERS)


def _use_amp(device) -> bool:
    return AMP and device.type == "cuda"


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    losses = []
    amp = _use_amp(device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)     # fp16 gradients need loss scaling
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.detach())          # stays on the GPU: no CPU<->GPU sync per step
        if step % 100 == 0:                   # one sync per 100 steps for the progress line
            print(f"  step {step:4d}  loss {torch.stack(losses[-100:]).float().mean().item():.3f}")
    return torch.stack(losses).float().cpu().tolist() if losses else []


def prepare_for_inference(model, device):
    model = model.to(device).eval()
    if _use_amp(device):
        model = model.half()          # preprocess() casts its output to conv1's dtype
    if COMPILE and device.type == "cuda":
        # Fuses preprocessing + small kernels. Compilation happens on the first call, i.e.
        # inside the bench's cold-start window: watch the `cold` column, not only img/s.
        model = torch.compile(model)
    return model


@torch.no_grad()
def infer_step(model, x):
    return model(x)
