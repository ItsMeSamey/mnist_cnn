from __future__ import annotations

import argparse
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from model import CLASS_COUNT, MODEL_FILE, UNKNOWN_CLASS, MnistNet, export_portable
from read_mnist import load_mnist


def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def load_training(data_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    # Intentionally only touches the official 60k training split.
    images, labels = load_mnist(data_dir / "train-images.idx3-ubyte", data_dir / "train-labels.idx1-ubyte")
    x = torch.from_numpy(images.copy()).unsqueeze(1).float().div_(255.0)
    y = torch.from_numpy(labels.astype("int64", copy=True))
    return x, y


def _mask_batch(base: torch.Tensor, changed: torch.Tensor, probability: float) -> torch.Tensor:
    mask = torch.rand(base.shape[0], 1, 1, 1, device=base.device) < probability
    return torch.where(mask, changed, base)


def _apply_subset(x: torch.Tensor, probability: float, transform) -> torch.Tensor:
    """Run expensive transforms only on the samples that will actually use them."""
    idx = torch.nonzero(torch.rand(x.shape[0], device=x.device) < probability, as_tuple=False).flatten()
    if idx.numel() == 0:
        return x
    out = x.clone()
    out[idx] = transform(x[idx])
    return out


def _affine(
    x: torch.Tensor,
    *,
    degrees: float = 18.0,
    scale_min: float = 0.84,
    scale_max: float = 1.18,
    shear_degrees: float = 12.0,
    translate: float = 0.17,
    tx_bias: float = 0.0,
    ty_bias: float = 0.0,
) -> torch.Tensor:
    n = x.shape[0]
    device, dtype = x.device, x.dtype
    angle = (torch.rand(n, device=device, dtype=dtype) * 2 - 1) * math.radians(degrees)
    scale_x = scale_min + torch.rand(n, device=device, dtype=dtype) * (scale_max - scale_min)
    scale_y = scale_min + torch.rand(n, device=device, dtype=dtype) * (scale_max - scale_min)
    shear = (torch.rand(n, device=device, dtype=dtype) * 2 - 1) * math.radians(shear_degrees)
    tx = tx_bias + (torch.rand(n, device=device, dtype=dtype) * 2 - 1) * translate
    ty = ty_bias + (torch.rand(n, device=device, dtype=dtype) * 2 - 1) * translate
    c, s, sh = torch.cos(angle), torch.sin(angle), torch.tan(shear)
    theta = torch.zeros(n, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = c / scale_x
    theta[:, 0, 1] = (-s + sh * c) / scale_y
    theta[:, 1, 0] = s / scale_x
    theta[:, 1, 1] = (c + sh * s) / scale_y
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def _elastic(x: torch.Tensor, max_strength: float = 0.085) -> torch.Tensor:
    n, _, h, w = x.shape
    noise = torch.randn(n, 2, 5, 5, device=x.device, dtype=x.dtype)
    flow = F.interpolate(noise, size=(h, w), mode="bicubic", align_corners=False)
    flow = F.avg_pool2d(flow, 5, stride=1, padding=2)
    strength = torch.rand(n, 1, 1, 1, device=x.device, dtype=x.dtype) * max_strength
    flow = torch.tanh(flow) * strength
    ys = torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=x.device, dtype=x.dtype)
    xs = torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=x.device, dtype=x.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1).unsqueeze(0).expand(n, -1, -1, -1).clone()
    grid += flow.permute(0, 2, 3, 1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def _wave(x: torch.Tensor, amplitude: float = 0.050) -> torch.Tensor:
    n, _, h, w = x.shape
    ys = torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=x.device, dtype=x.dtype)
    xs = torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=x.device, dtype=x.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    phase_x = torch.rand(n, 1, 1, device=x.device, dtype=x.dtype) * math.tau
    phase_y = torch.rand(n, 1, 1, device=x.device, dtype=x.dtype) * math.tau
    amp_x = torch.rand(n, 1, 1, device=x.device, dtype=x.dtype) * amplitude
    amp_y = torch.rand(n, 1, 1, device=x.device, dtype=x.dtype) * amplitude
    frequency_x = 1.3 + torch.rand(n, 1, 1, device=x.device, dtype=x.dtype) * 1.5
    frequency_y = 1.3 + torch.rand(n, 1, 1, device=x.device, dtype=x.dtype) * 1.5
    gx = xx + amp_x * torch.sin(yy * math.pi * frequency_x + phase_x)
    gy = yy + amp_y * torch.sin(xx * math.pi * frequency_y + phase_y)
    return F.grid_sample(x, torch.stack((gx, gy), dim=-1), mode="bilinear", padding_mode="zeros", align_corners=False)


def _perspective_like(x: torch.Tensor, strength: float = 0.10) -> torch.Tensor:
    n, _, h, w = x.shape
    ys = torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=x.device, dtype=x.dtype)
    xs = torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=x.device, dtype=x.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    px = (torch.rand(n, 1, 1, device=x.device, dtype=x.dtype) * 2 - 1) * strength
    py = (torch.rand(n, 1, 1, device=x.device, dtype=x.dtype) * 2 - 1) * strength
    den = torch.clamp(1 + px * xx + py * yy, 0.72, 1.32)
    gx = xx / den
    gy = yy / den
    return F.grid_sample(x, torch.stack((gx, gy), dim=-1), mode="bilinear", padding_mode="zeros", align_corners=False)


def _blur(x: torch.Tensor) -> torch.Tensor:
    kernel = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], device=x.device, dtype=x.dtype).reshape(1, 1, 3, 3) / 16
    return F.conv2d(x, kernel, padding=1)


def _motion_blur(x: torch.Tensor) -> torch.Tensor:
    kernels = torch.tensor(
        [
            [[0, 0, 0], [1, 1, 1], [0, 0, 0]],
            [[0, 1, 0], [0, 1, 0], [0, 1, 0]],
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[0, 0, 1], [0, 1, 0], [1, 0, 0]],
        ],
        device=x.device,
        dtype=x.dtype,
    ).unsqueeze(1) / 3
    choice = int(torch.randint(0, 4, (), device=x.device).item())
    # A single blur direction per selected sub-batch avoids four full convolutions.
    kernel = kernels[choice : choice + 1]
    return F.conv2d(x, kernel, padding=1)


def _morphology(x: torch.Tensor) -> torch.Tensor:
    dilated = F.max_pool2d(x, 3, stride=1, padding=1)
    eroded = -F.max_pool2d(-x, 3, stride=1, padding=1)
    selector = torch.rand(x.shape[0], 1, 1, 1, device=x.device)
    return torch.where(selector < 0.5, dilated, eroded)


def _downsample(x: torch.Tensor) -> torch.Tensor:
    size = 12 + 2 * int(torch.randint(0, 5, ()).item())
    small = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return F.interpolate(small, size=(28, 28), mode="bilinear", align_corners=False)


def _cutout(x: torch.Tensor, probability: float = 0.12, max_size: int = 7) -> torch.Tensor:
    n = x.shape[0]
    yy = torch.arange(28, device=x.device).reshape(1, 1, 28, 1)
    xx = torch.arange(28, device=x.device).reshape(1, 1, 1, 28)
    h = torch.randint(2, max_size + 1, (n, 1, 1, 1), device=x.device)
    w = torch.randint(2, max_size + 1, (n, 1, 1, 1), device=x.device)
    y0 = torch.randint(0, 28, (n, 1, 1, 1), device=x.device)
    x0 = torch.randint(0, 28, (n, 1, 1, 1), device=x.device)
    erase = (yy >= y0) & (yy < y0 + h) & (xx >= x0) & (xx < x0 + w)
    apply = torch.rand(n, 1, 1, 1, device=x.device) < probability
    return torch.where(erase & apply, torch.zeros((), device=x.device, dtype=x.dtype), x)


def _stray_line(x: torch.Tensor, probability: float = 0.06) -> torch.Tensor:
    n = x.shape[0]
    ys = torch.linspace(-1, 1, 28, device=x.device, dtype=x.dtype).reshape(1, 1, 28, 1)
    xs = torch.linspace(-1, 1, 28, device=x.device, dtype=x.dtype).reshape(1, 1, 1, 28)
    angle = torch.rand(n, 1, 1, 1, device=x.device, dtype=x.dtype) * math.pi
    offset = (torch.rand(n, 1, 1, 1, device=x.device, dtype=x.dtype) * 2 - 1) * 0.75
    width = 0.018 + torch.rand(n, 1, 1, 1, device=x.device, dtype=x.dtype) * 0.055
    distance = torch.abs(torch.cos(angle) * xs + torch.sin(angle) * ys - offset)
    line = torch.clamp(1 - distance / width, 0, 1)
    intensity = 0.25 + torch.rand(n, 1, 1, 1, device=x.device, dtype=x.dtype) * 0.65
    changed = torch.maximum(x, line * intensity)
    return _mask_batch(x, changed, probability)


def augment_digits(x: torch.Tensor) -> torch.Tensor:
    """Strong but label-preserving augmentation for actual digit classes."""
    clean = x
    x = _affine(x)
    x = _apply_subset(x, 0.22, _elastic)
    x = _apply_subset(x, 0.09, _wave)
    x = _apply_subset(x, 0.10, _perspective_like)
    x = _apply_subset(x, 0.14, _morphology)
    x = _apply_subset(x, 0.15, _blur)
    x = _apply_subset(x, 0.06, _motion_blur)

    def sharpen(part: torch.Tensor) -> torch.Tensor:
        blurred = _blur(part)
        return torch.clamp(part + (part - blurred) * 0.9, 0, 1)

    x = _apply_subset(x, 0.10, sharpen)
    x = _apply_subset(x, 0.09, _downsample)

    n = x.shape[0]
    mean = x.mean(dim=(2, 3), keepdim=True)
    contrast = 0.72 + torch.rand(n, 1, 1, 1, device=x.device) * 0.62
    brightness = (torch.rand(n, 1, 1, 1, device=x.device) * 2 - 1) * 0.09
    x = (x - mean) * contrast + mean + brightness
    gamma = 0.72 + torch.rand(n, 1, 1, 1, device=x.device) * 0.62
    x = torch.clamp(x, 0, 1).pow(gamma)

    gradient_x = torch.linspace(-1, 1, 28, device=x.device, dtype=x.dtype).reshape(1, 1, 1, 28)
    gradient_y = gradient_x.transpose(2, 3)
    gx = (torch.rand(n, 1, 1, 1, device=x.device) * 2 - 1) * 0.045
    gy = (torch.rand(n, 1, 1, 1, device=x.device) * 2 - 1) * 0.045
    x = x + gx * gradient_x + gy * gradient_y

    gaussian = torch.randn_like(x) * (torch.rand(n, 1, 1, 1, device=x.device) * 0.060)
    speckle = x * torch.randn_like(x) * (torch.rand(n, 1, 1, 1, device=x.device) * 0.050)
    x = x + gaussian + speckle

    impulse = torch.rand_like(x)
    x = torch.where(impulse < 0.0025, torch.zeros((), device=x.device, dtype=x.dtype), x)
    x = torch.where(impulse > 0.9975, torch.ones((), device=x.device, dtype=x.dtype), x)

    levels = torch.randint(10, 65, (n, 1, 1, 1), device=x.device).to(x.dtype)
    x = _mask_batch(x, torch.round(torch.clamp(x, 0, 1) * levels) / levels, 0.09)

    threshold = 0.20 + torch.rand(n, 1, 1, 1, device=x.device) * 0.45
    binary = (x > threshold).to(x.dtype)
    x = _mask_batch(x, binary, 0.035)
    x = _cutout(x)
    x = _stray_line(x)
    x = torch.clamp(x, 0, 1)
    # Keep a real clean-data path. This matters for squeezing the last fraction of
    # a percent out of MNIST instead of training exclusively on shifted images.
    keep_clean = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < 0.12
    return torch.where(keep_clean, clean, x)


def _sample_different(
    pool_x: torch.Tensor,
    pool_y: torch.Tensor,
    count: int,
    device: torch.device,
    copies: int = 2,
) -> list[torch.Tensor]:
    indices: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for copy_index in range(copies):
        idx = torch.randint(0, len(pool_x), (count,))
        if copy_index:
            for _ in range(8):
                bad = torch.zeros(count, dtype=torch.bool)
                for old in labels:
                    bad |= pool_y[idx] == old
                if not bad.any():
                    break
                idx[bad] = torch.randint(0, len(pool_x), (int(bad.sum()),))
        indices.append(idx)
        labels.append(pool_y[idx])
    return [pool_x[idx].to(device, non_blocking=True) for idx in indices]


def _unknown_overlap(pool_x: torch.Tensor, pool_y: torch.Tensor, count: int, device: torch.device) -> torch.Tensor:
    a, b, c = _sample_different(pool_x, pool_y, count, device, copies=3)
    a = _affine(a, degrees=22, scale_min=0.78, scale_max=1.12, shear_degrees=16, translate=0.13)
    b = _affine(b, degrees=22, scale_min=0.78, scale_max=1.12, shear_degrees=16, translate=0.13)
    c = _affine(c, degrees=22, scale_min=0.78, scale_max=1.12, shear_degrees=16, translate=0.13)
    out = torch.maximum(a, b * (0.72 + torch.rand(count, 1, 1, 1, device=device) * 0.28))
    use_third = torch.rand(count, 1, 1, 1, device=device) < 0.45
    out = torch.where(use_third, torch.maximum(out, c * 0.82), out)
    return torch.clamp(out, 0, 1)


def _unknown_overlap_same(pool_x: torch.Tensor, pool_y: torch.Tensor, count: int, device: torch.device) -> torch.Tensor:
    # Two or three displaced renderings of the same source digit. Exact overlap would
    # be indistinguishable from a thick valid glyph, so force a visible relative offset.
    (base,) = _sample_different(pool_x, pool_y, count, device, copies=1)
    a = _affine(base, degrees=16, scale_min=0.82, scale_max=1.10, shear_degrees=12, translate=0.05, tx_bias=0.13)
    b = _affine(base, degrees=16, scale_min=0.82, scale_max=1.10, shear_degrees=12, translate=0.05, tx_bias=-0.13)
    out = torch.maximum(a, b * (0.72 + torch.rand(count, 1, 1, 1, device=device) * 0.28))
    use_third = torch.rand(count, 1, 1, 1, device=device) < 0.28
    c = _affine(base, degrees=20, scale_min=0.76, scale_max=1.06, shear_degrees=14, translate=0.06, ty_bias=0.14)
    return torch.where(use_third, torch.maximum(out, c * 0.82), out)


def _unknown_multiple(pool_x: torch.Tensor, pool_y: torch.Tensor, count: int, device: torch.device) -> torch.Tensor:
    a, b, c = _sample_different(pool_x, pool_y, count, device, copies=3)
    # Multiple readable glyphs in one 28x28 field. This catches written "12"/"407" as reject.
    a = _affine(a, degrees=10, scale_min=0.58, scale_max=0.78, shear_degrees=8, translate=0.05, tx_bias=0.38)
    b = _affine(b, degrees=10, scale_min=0.58, scale_max=0.78, shear_degrees=8, translate=0.05, tx_bias=-0.38)
    out = torch.maximum(a, b)
    use_third = torch.rand(count, 1, 1, 1, device=device) < 0.35
    c = _affine(c, degrees=10, scale_min=0.50, scale_max=0.68, shear_degrees=8, translate=0.04, ty_bias=-0.38)
    return torch.where(use_third, torch.maximum(out, c), out)


def _unknown_corrupted_digit(pool_x: torch.Tensor, pool_y: torch.Tensor, count: int, device: torch.device) -> torch.Tensor:
    (x,) = _sample_different(pool_x, pool_y, count, device, copies=1)
    x = _affine(x, degrees=35, scale_min=0.65, scale_max=1.35, shear_degrees=25, translate=0.28)
    x = _elastic(x, 0.16)
    std = 0.22 + torch.rand(count, 1, 1, 1, device=device) * 0.55
    x = x + torch.randn_like(x) * std
    x = _cutout(x, probability=0.78, max_size=16)
    impulse = torch.rand_like(x)
    x = torch.where(impulse < 0.06, torch.zeros((), device=device), x)
    x = torch.where(impulse > 0.94, torch.ones((), device=device), x)
    return torch.clamp(x, 0, 1)


def _unknown_noise(count: int, device: torch.device) -> torch.Tensor:
    x = torch.rand(count, 1, 28, 28, device=device)
    binary = (torch.rand_like(x) > (0.35 + torch.rand(count, 1, 1, 1, device=device) * 0.30)).float()
    x = torch.where((torch.rand(count, 1, 1, 1, device=device) < 0.45), binary, x)
    return _mask_batch(x, _blur(x), 0.35)


def _unknown_sparse(count: int, device: torch.device) -> torch.Tensor:
    density = 0.001 + torch.rand(count, 1, 1, 1, device=device) * 0.035
    x = (torch.rand(count, 1, 28, 28, device=device) < density).float()
    x *= 0.35 + torch.rand(count, 1, 1, 1, device=device) * 0.65
    return _mask_batch(x, F.max_pool2d(x, 3, stride=1, padding=1), 0.25)


def _unknown_blobs(count: int, device: torch.device) -> torch.Tensor:
    size = 3 + int(torch.randint(0, 4, ()).item())
    coarse = torch.rand(count, 1, size, size, device=device)
    x = F.interpolate(coarse, size=(28, 28), mode="bicubic", align_corners=False)
    threshold = 0.40 + torch.rand(count, 1, 1, 1, device=device) * 0.30
    x = (x > threshold).float() * (0.35 + torch.rand(count, 1, 1, 1, device=device) * 0.65)
    return _mask_batch(x, _blur(x), 0.45)


def _unknown_scribble(count: int, device: torch.device) -> torch.Tensor:
    ys = torch.linspace(-1, 1, 28, device=device).reshape(1, 1, 28, 1)
    xs = torch.linspace(-1, 1, 28, device=device).reshape(1, 1, 1, 28)
    out = torch.zeros(count, 1, 28, 28, device=device)
    line_count = 1 + int(torch.randint(0, 4, ()).item())
    for _ in range(line_count):
        angle = torch.rand(count, 1, 1, 1, device=device) * math.pi
        offset = (torch.rand(count, 1, 1, 1, device=device) * 2 - 1) * 0.85
        width = 0.018 + torch.rand(count, 1, 1, 1, device=device) * 0.09
        distance = torch.abs(torch.cos(angle) * xs + torch.sin(angle) * ys - offset)
        out = torch.maximum(out, torch.clamp(1 - distance / width, 0, 1))
    return _mask_batch(out, _blur(out), 0.35)


def _unknown_fragment(pool_x: torch.Tensor, pool_y: torch.Tensor, count: int, device: torch.device) -> torch.Tensor:
    (x,) = _sample_different(pool_x, pool_y, count, device, copies=1)
    yy = torch.arange(28, device=device).reshape(1, 1, 28, 1)
    xx = torch.arange(28, device=device).reshape(1, 1, 1, 28)
    cx = torch.randint(0, 28, (count, 1, 1, 1), device=device)
    cy = torch.randint(0, 28, (count, 1, 1, 1), device=device)
    radius = 2 + torch.randint(0, 6, (count, 1, 1, 1), device=device)
    keep = ((xx - cx).square() + (yy - cy).square()) <= radius.square()
    return x * keep


def _unknown_texture(count: int, device: torch.device) -> torch.Tensor:
    ys = torch.linspace(-math.pi, math.pi, 28, device=device).reshape(1, 1, 28, 1)
    xs = torch.linspace(-math.pi, math.pi, 28, device=device).reshape(1, 1, 1, 28)
    fx = 1.5 + torch.rand(count, 1, 1, 1, device=device) * 7.0
    fy = 1.5 + torch.rand(count, 1, 1, 1, device=device) * 7.0
    phase = torch.rand(count, 1, 1, 1, device=device) * math.tau
    x = 0.5 + 0.5 * torch.sin(xs * fx + ys * fy + phase)
    return x * (0.25 + torch.rand(count, 1, 1, 1, device=device) * 0.75)


def _unknown_blank(count: int, device: torch.device) -> torch.Tensor:
    level = torch.rand(count, 1, 1, 1, device=device) * 0.035
    return torch.rand(count, 1, 28, 28, device=device) * level


UNKNOWN_KINDS = (
    "overlap_different_2_or_3",
    "overlap_same_2_or_3",
    "multiple_digits",
    "destroyed_digit",
    "white_noise",
    "few_pixels",
    "random_blobs",
    "scribble",
    "digit_fragment",
    "texture",
    "blank_or_faint",
)


def make_rejects(
    pool_x: torch.Tensor,
    pool_y: torch.Tensor,
    count: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate class-10 examples without ever consulting the MNIST test set."""
    if count <= 0:
        return torch.empty(0, 1, 28, 28, device=device)
    kind = torch.randint(0, len(UNKNOWN_KINDS), (count,))
    out = torch.empty(count, 1, 28, 28, device=device)
    for k in range(len(UNKNOWN_KINDS)):
        positions = torch.nonzero(kind == k, as_tuple=False).flatten()
        n = len(positions)
        if n == 0:
            continue
        if k == 0:
            made = _unknown_overlap(pool_x, pool_y, n, device)
        elif k == 1:
            made = _unknown_overlap_same(pool_x, pool_y, n, device)
        elif k == 2:
            made = _unknown_multiple(pool_x, pool_y, n, device)
        elif k == 3:
            made = _unknown_corrupted_digit(pool_x, pool_y, n, device)
        elif k == 4:
            made = _unknown_noise(n, device)
        elif k == 5:
            made = _unknown_sparse(n, device)
        elif k == 6:
            made = _unknown_blobs(n, device)
        elif k == 7:
            made = _unknown_scribble(n, device)
        elif k == 8:
            made = _unknown_fragment(pool_x, pool_y, n, device)
        elif k == 9:
            made = _unknown_texture(n, device)
        else:
            made = _unknown_blank(n, device)
        out[positions.to(device)] = made
    return torch.clamp(out, 0, 1)


@torch.no_grad()
def evaluate_digits(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    rejected = 0
    for start in range(0, len(images), batch_size):
        x = images[start : start + batch_size].to(device, non_blocking=True)
        y = labels[start : start + batch_size].to(device, non_blocking=True)
        logits = model(x.contiguous(memory_format=torch.channels_last))
        total_loss += F.cross_entropy(logits, y, reduction="sum").item()
        prediction = logits.argmax(1)
        correct += (prediction == y).sum().item()
        rejected += (prediction == UNKNOWN_CLASS).sum().item()
    return total_loss / len(images), correct / len(images), rejected / len(images)


@torch.no_grad()
def evaluate_rejects(model: nn.Module, rejects: torch.Tensor, batch_size: int, device: torch.device) -> float:
    if len(rejects) == 0:
        return 0.0
    model.eval()
    correct = 0
    for start in range(0, len(rejects), batch_size):
        x = rejects[start : start + batch_size].to(device, non_blocking=True)
        prediction = model(x.contiguous(memory_format=torch.channels_last)).argmax(1)
        correct += (prediction == UNKNOWN_CLASS).sum().item()
    return correct / len(rejects)


@torch.no_grad()
def recalibrate_bn(
    model: nn.Module,
    images: torch.Tensor,
    batch_size: int,
    device: torch.device,
    max_images: int | None = None,
) -> None:
    """Fit BN running statistics to clean canonical digits, never OOD rejects."""
    if max_images is not None:
        images = images[:max_images]
    batch_norms = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    for module in batch_norms:
        module.reset_running_stats()
        module.momentum = None
    model.train()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d)):
            module.eval()
    for start in range(0, len(images), batch_size):
        x = images[start : start + batch_size]
        if len(x) < 2:
            break
        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        model(x)
    model.eval()


def _batchnorm_mode(model: nn.Module, training: bool) -> None:
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            module.train(training)


def _state_to_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _make_validation_rejects(
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    count: int,
    device: torch.device,
    seed: int,
    batch_size: int,
) -> torch.Tensor:
    if count <= 0:
        return torch.empty(0, 1, 28, 28)
    chunks: list[torch.Tensor] = []
    fork_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        for start in range(0, count, batch_size):
            n = min(batch_size, count - start)
            chunks.append(make_rejects(val_x, val_y, n, device).cpu())
    return torch.cat(chunks, dim=0)


def train_model(
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    epochs: int,
    batch_size: int,
    seed: int,
    val_count: int,
    reject_fraction: float,
    reject_weight: float,
    reject_validation_count: int,
    learning_rate: float,
    weight_decay: float,
    label_smoothing: float,
    device: torch.device,
    amp: bool,
    checkpoint: Path | None = None,
    resume: bool = False,
    run_epochs: int = 0,
    max_steps_per_epoch: int = 0,
) -> tuple[MnistNet, int, float, bool]:
    seed_all(seed)
    generator = torch.Generator().manual_seed(seed + 99)
    perm = torch.randperm(len(images), generator=generator)
    if val_count:
        val_idx, train_idx = perm[:val_count], perm[val_count:]
        val_x, val_y = images[val_idx], labels[val_idx]
        train_x, train_y = images[train_idx], labels[train_idx]
        val_rejects = _make_validation_rejects(
            val_x,
            val_y,
            min(reject_validation_count, max(1, val_count * 2)),
            device,
            seed ^ 0xA17C9E31,
            min(batch_size, 512),
        )
    else:
        train_x, train_y = images, labels
        val_x = val_y = val_rejects = None

    model = MnistNet().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.99), weight_decay=weight_decay)
    full_steps = math.ceil(len(train_x) / batch_size)
    steps_per_epoch = min(full_steps, max_steps_per_epoch) if max_steps_per_epoch else full_steps
    total_steps = max(1, epochs * steps_per_epoch)
    warmup = max(1, steps_per_epoch // 2)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return 0.12 + 0.88 * step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.025 + 0.975 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    class_weights = torch.ones(CLASS_COUNT, device=device)
    class_weights[UNKNOWN_CLASS] = reject_weight
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")

    best_state: dict[str, torch.Tensor] | None = None
    best_score = -1.0
    best_epoch = epochs
    start_epoch = 1
    config = {
        "epochs": epochs,
        "batch_size": batch_size,
        "val_count": val_count,
        "seed": seed,
        "reject_fraction": reject_fraction,
        "reject_weight": reject_weight,
        "reject_validation_count": reject_validation_count,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "max_steps_per_epoch": max_steps_per_epoch,
    }

    if resume and checkpoint is not None and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["config"] != config:
            raise ValueError("checkpoint training configuration does not match")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        for optimizer_state in optimizer.state.values():
            for key, value in optimizer_state.items():
                if torch.is_tensor(value):
                    optimizer_state[key] = value.to(device)
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        best_state = state["best_state"]
        best_score = state["best_score"]
        best_epoch = state["best_epoch"]
        start_epoch = state["epoch"] + 1
        print(f"resumed_after_epoch={state['epoch']}", flush=True)

    last_epoch = epochs if run_epochs <= 0 else min(epochs, start_epoch + run_epochs - 1)
    reject_count = round(batch_size * reject_fraction / max(1e-6, 1 - reject_fraction))

    for epoch in range(start_epoch, last_epoch + 1):
        torch.manual_seed(seed + epoch * 0x9E3779B1)
        order = torch.randperm(len(train_x), generator=torch.Generator().manual_seed(seed ^ (epoch * 0x45D9F3B)))
        model.train()
        running = 0.0
        seen = 0
        digit_correct = 0
        reject_correct = 0
        reject_seen = 0

        for step_in_epoch in range(steps_per_epoch):
            start = step_in_epoch * batch_size
            idx = order[start : min(start + batch_size, len(order))]
            if len(idx) == 0:
                break
            digit_x = train_x[idx].to(device, non_blocking=True)
            digit_y = train_y[idx].to(device, non_blocking=True)
            digit_x = augment_digits(digit_x)
            n_reject = max(1, round(len(idx) * reject_count / batch_size)) if reject_count else 0
            reject_x = make_rejects(train_x, train_y, n_reject, device)
            reject_y = torch.full((n_reject,), UNKNOWN_CLASS, dtype=torch.long, device=device)
            digit_x = digit_x.contiguous(memory_format=torch.channels_last)
            reject_x = reject_x.contiguous(memory_format=torch.channels_last)

            optimizer.zero_grad(set_to_none=True)
            amp_context = torch.autocast(device_type="cuda", dtype=torch.float16) if scaler.is_enabled() else nullcontext()
            with amp_context:
                # OOD/noise samples must not poison BatchNorm running statistics.
                # Update BN from actual digits, then classify rejects with those same
                # statistics while still training every affine weight and dropout path.
                digit_logits = model(digit_x)
                _batchnorm_mode(model, False)
                reject_logits = model(reject_x) if n_reject else torch.empty(0, CLASS_COUNT, device=device)
                _batchnorm_mode(model, True)
                logits = torch.cat((digit_logits, reject_logits), dim=0)
                y = torch.cat((digit_y, reject_y), dim=0)
                loss = criterion(logits, y)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                optimizer.step()
            scheduler.step()

            total_batch = len(digit_y) + len(reject_y)
            running += loss.item() * total_batch
            seen += total_batch
            digit_correct += (digit_logits.detach().argmax(1) == digit_y).sum().item()
            reject_correct += (reject_logits.detach().argmax(1) == UNKNOWN_CLASS).sum().item()
            reject_seen += len(reject_y)

        if val_x is not None and val_y is not None and val_rejects is not None:
            candidate = MnistNet().to(device=device, memory_format=torch.channels_last)
            candidate.load_state_dict(model.state_dict())
            recalibrate_bn(candidate, train_x, batch_size * 2, device, max_images=min(6000, len(train_x)))
            val_loss, val_digit_acc, false_reject = evaluate_digits(candidate, val_x, val_y, batch_size * 2, device)
            val_reject_acc = evaluate_rejects(candidate, val_rejects, batch_size * 2, device)
            # Digit accuracy dominates. Reject accuracy breaks near-ties; false rejection is explicitly costly.
            score = val_digit_acc + 0.08 * val_reject_acc - 0.25 * false_reject
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = _state_to_cpu(candidate)
            del candidate
            print(
                f"epoch={epoch:02d} loss={running/seen:.4f} "
                f"train_digit_aug={digit_correct/max(1, seen-reject_seen):.4%} "
                f"train_reject={reject_correct/max(1, reject_seen):.4%} "
                f"val_loss={val_loss:.4f} val_digit={val_digit_acc:.4%} "
                f"val_false_reject={false_reject:.4%} val_reject={val_reject_acc:.4%} score={score:.6f}",
                flush=True,
            )
        else:
            print(
                f"epoch={epoch:02d} loss={running/seen:.4f} "
                f"train_digit_aug={digit_correct/max(1, seen-reject_seen):.4%} "
                f"train_reject={reject_correct/max(1, reject_seen):.4%}",
                flush=True,
            )

        if checkpoint is not None:
            torch.save(
                {
                    "epoch": epoch,
                    "config": config,
                    "model": _state_to_cpu(model),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_state": best_state,
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                },
                checkpoint,
            )

    complete = last_epoch >= epochs
    if complete:
        if best_state is not None:
            model.load_state_dict(best_state)
        else:
            recalibrate_bn(model, train_x, batch_size * 2, device)
    return model, best_epoch, best_score, complete


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the 11-class Zig-compatible MNIST/reject CNN with PyTorch")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=768, help="real MNIST digits per optimizer step; synthetic rejects are added")
    parser.add_argument("--validation", type=int, default=5000, help="held-out examples from the 60k training split; 0 uses all 60k")
    parser.add_argument("--reject-fraction", type=float, default=0.22, help="fraction of each final batch assigned to class 10")
    parser.add_argument("--reject-weight", type=float, default=0.72, help="loss weight for class 10")
    parser.add_argument("--reject-validation", type=int, default=5000, help="deterministic synthetic rejects for validation")
    parser.add_argument("--lr", type=float, default=2.6e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.018)
    parser.add_argument("--seed", type=int, default=0xC0FFEE)
    parser.add_argument("--output", type=Path, default=Path(MODEL_FILE))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-epochs", type=int, default=0, help="limit this invocation; 0 runs through --epochs")
    parser.add_argument("--max-steps-per-epoch", type=int, default=0, help="debug/probe only; 0 uses the entire training split")
    args = parser.parse_args()

    if not 0 <= args.validation < 60000:
        parser.error("--validation must be in [0,60000)")
    if not 0 <= args.reject_fraction < 0.5:
        parser.error("--reject-fraction must be in [0,0.5)")
    if not 0 < args.reject_weight <= 2:
        parser.error("--reject-weight must be in (0,2]")
    if args.batch_size < 1 or args.epochs < 1:
        parser.error("--batch-size and --epochs must be positive")
    if args.lr <= 0 or args.weight_decay < 0 or not 0 <= args.label_smoothing < 0.2:
        parser.error("invalid optimizer/loss hyperparameter")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = resolve_device(args.device)
    print(f"device={device} threads={args.threads} unknown_class={UNKNOWN_CLASS} reject_kinds={len(UNKNOWN_KINDS)}", flush=True)

    images, labels = load_training(args.data_dir)
    model, best_epoch, best_score, complete = train_model(
        images,
        labels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        val_count=args.validation,
        reject_fraction=args.reject_fraction,
        reject_weight=args.reject_weight,
        reject_validation_count=args.reject_validation,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        device=device,
        amp=args.amp,
        checkpoint=args.checkpoint,
        resume=args.resume,
        run_epochs=args.run_epochs,
        max_steps_per_epoch=args.max_steps_per_epoch,
    )
    if not complete:
        print(f"checkpoint_only={args.checkpoint} best_validation_epoch={best_epoch} best_validation_score={best_score:.6f}")
        return

    count = export_portable(model, args.output)
    if args.validation:
        print(f"best_validation_epoch={best_epoch} best_validation_score={best_score:.6f}")
        print(f"final_training_hint=python3 train.py --validation 0 --epochs {best_epoch} --output {args.output}")
    print(f"exported={args.output} parameters={count} bytes={args.output.stat().st_size}")


if __name__ == "__main__":
    main()
