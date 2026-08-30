from __future__ import annotations

import copy
import struct
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

IMAGE_MEAN = 0.13066048
IMAGE_STD = 0.3081078
MODEL_FILE = "models/mnist_reject_v4.mnz"
MAGIC = b"MNISTZ4\0"
VERSION = 4
ARCHITECTURE_ID = 1
CLASS_COUNT = 11
UNKNOWN_CLASS = 10
HEADER = struct.Struct("<IIIIff")


class MnistNet(nn.Module):
    """Training graph. BatchNorm and dropout disappear from the exported graph."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(1, 32, 5, padding=2, bias=False)
        self.bn_stem = nn.BatchNorm2d(32)

        self.dw1 = nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False)
        self.bn_dw1 = nn.BatchNorm2d(32)
        self.pw1 = nn.Conv2d(32, 64, 1, bias=False)
        self.bn_pw1 = nn.BatchNorm2d(64)

        self.dw2 = nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False)
        self.bn_dw2 = nn.BatchNorm2d(64)
        self.pw2 = nn.Conv2d(64, 96, 1, bias=False)
        self.bn_pw2 = nn.BatchNorm2d(96)

        self.dw3 = nn.Conv2d(96, 96, 3, padding=1, groups=96, bias=False)
        self.bn_dw3 = nn.BatchNorm2d(96)
        self.pw3 = nn.Conv2d(96, 128, 1, bias=False)
        self.bn_pw3 = nn.BatchNorm2d(128)

        self.dw4 = nn.Conv2d(128, 128, 3, padding=1, groups=128, bias=False)
        self.bn_dw4 = nn.BatchNorm2d(128)
        self.pw4 = nn.Conv2d(128, 128, 1, bias=False)
        self.bn_pw4 = nn.BatchNorm2d(128)

        self.fc1 = nn.Linear(128 * 3 * 3, 160, bias=False)
        self.bn_fc1 = nn.BatchNorm1d(160)
        self.fc2 = nn.Linear(160, 64, bias=False)
        self.bn_fc2 = nn.BatchNorm1d(64)
        self.out = nn.Linear(64, CLASS_COUNT)

        self.spatial_dropout = nn.Dropout2d(0.08)
        self.dropout1 = nn.Dropout(0.24)
        self.dropout2 = nn.Dropout(0.10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - IMAGE_MEAN) / IMAGE_STD
        x = F.relu(self.bn_stem(self.stem(x)), inplace=True)
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn_dw1(self.dw1(x)), inplace=True)
        x = F.relu(self.bn_pw1(self.pw1(x)), inplace=True)
        x = F.relu(self.bn_dw2(self.dw2(x)), inplace=True)
        x = F.relu(self.bn_pw2(self.pw2(x)), inplace=True)
        x = F.max_pool2d(x, 2)
        x = self.spatial_dropout(x)

        x = F.relu(self.bn_dw3(self.dw3(x)), inplace=True)
        x = F.relu(self.bn_pw3(self.pw3(x)), inplace=True)
        x = F.relu(self.bn_dw4(self.dw4(x)), inplace=True)
        x = F.relu(self.bn_pw4(self.pw4(x)), inplace=True)
        x = F.max_pool2d(x, 2)

        x = torch.flatten(x, 1)
        x = self.dropout1(F.relu(self.bn_fc1(self.fc1(x)), inplace=True))
        x = self.dropout2(F.relu(self.bn_fc2(self.fc2(x)), inplace=True))
        return self.out(x)


class PortableMnistNet(nn.Module):
    """Inference graph matching fast_model.zig exactly."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(1, 32, 5, padding=2, bias=True)
        self.dw1 = nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=True)
        self.pw1 = nn.Conv2d(32, 64, 1, bias=True)
        self.dw2 = nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=True)
        self.pw2 = nn.Conv2d(64, 96, 1, bias=True)
        self.dw3 = nn.Conv2d(96, 96, 3, padding=1, groups=96, bias=True)
        self.pw3 = nn.Conv2d(96, 128, 1, bias=True)
        self.dw4 = nn.Conv2d(128, 128, 3, padding=1, groups=128, bias=True)
        self.pw4 = nn.Conv2d(128, 128, 1, bias=True)
        self.fc1 = nn.Linear(128 * 3 * 3, 160, bias=True)
        self.fc2 = nn.Linear(160, 64, bias=True)
        self.out = nn.Linear(64, CLASS_COUNT, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - IMAGE_MEAN) / IMAGE_STD
        x = F.relu(self.stem(x), inplace=True)
        x = F.max_pool2d(x, 2)
        x = F.relu(self.dw1(x), inplace=True)
        x = F.relu(self.pw1(x), inplace=True)
        x = F.relu(self.dw2(x), inplace=True)
        x = F.relu(self.pw2(x), inplace=True)
        x = F.max_pool2d(x, 2)
        x = F.relu(self.dw3(x), inplace=True)
        x = F.relu(self.pw3(x), inplace=True)
        x = F.relu(self.dw4(x), inplace=True)
        x = F.relu(self.pw4(x), inplace=True)
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x), inplace=True)
        x = F.relu(self.fc2(x), inplace=True)
        return self.out(x)


def _fold(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    bn: nn.modules.batchnorm._BatchNorm,
) -> tuple[torch.Tensor, torch.Tensor]:
    w = weight.detach().float().cpu()
    b = torch.zeros(w.shape[0], dtype=torch.float32) if bias is None else bias.detach().float().cpu()
    scale = bn.weight.detach().float().cpu() / torch.sqrt(bn.running_var.detach().float().cpu() + bn.eps)
    w = w * scale.reshape([w.shape[0]] + [1] * (w.ndim - 1))
    b = bn.bias.detach().float().cpu() + (b - bn.running_mean.detach().float().cpu()) * scale
    return w.contiguous(), b.contiguous()


def make_portable(model: MnistNet) -> PortableMnistNet:
    source = copy.deepcopy(model).eval().cpu()
    target = PortableMnistNet().eval()
    pairs = (
        (source.stem, source.bn_stem, target.stem),
        (source.dw1, source.bn_dw1, target.dw1),
        (source.pw1, source.bn_pw1, target.pw1),
        (source.dw2, source.bn_dw2, target.dw2),
        (source.pw2, source.bn_pw2, target.pw2),
        (source.dw3, source.bn_dw3, target.dw3),
        (source.pw3, source.bn_pw3, target.pw3),
        (source.dw4, source.bn_dw4, target.dw4),
        (source.pw4, source.bn_pw4, target.pw4),
        (source.fc1, source.bn_fc1, target.fc1),
        (source.fc2, source.bn_fc2, target.fc2),
    )
    with torch.no_grad():
        for layer, bn, out in pairs:
            weight, bias = _fold(layer.weight, layer.bias, bn)
            out.weight.copy_(weight)
            out.bias.copy_(bias)
        target.out.weight.copy_(source.out.weight.detach().float().cpu())
        target.out.bias.copy_(source.out.bias.detach().float().cpu())
    return target


def _blob(tensor: torch.Tensor) -> bytes:
    # The deployment format is fp16. Inference runtimes expand to fp32 once at
    # load time, retaining the fast fp32 SIMD kernels while halving model bytes.
    return tensor.detach().float().cpu().contiguous().numpy().astype("<f2", copy=False).tobytes(order="C")


def _write_standard_conv(file, layer: nn.Conv2d) -> int:
    # Zig wants [kernel_y][kernel_x][input_channel][output_channel].
    weight = layer.weight.permute(2, 3, 1, 0)
    file.write(_blob(weight))
    file.write(_blob(layer.bias))
    return weight.numel() + layer.bias.numel()


def _write_depthwise(file, layer: nn.Conv2d) -> int:
    # PyTorch depthwise is [channel][1][ky][kx]; Zig wants [ky][kx][channel].
    weight = layer.weight[:, 0].permute(1, 2, 0)
    file.write(_blob(weight))
    file.write(_blob(layer.bias))
    return weight.numel() + layer.bias.numel()


def _write_dense(file, layer: nn.Linear) -> int:
    # Input-major lets Zig SIMD across output neurons.
    weight = layer.weight.t()
    file.write(_blob(weight))
    file.write(_blob(layer.bias))
    return weight.numel() + layer.bias.numel()


def _write_fc1(file, layer: nn.Linear) -> int:
    # PyTorch flattens NCHW as [channel][y][x]. Zig keeps activations NHWC as
    # [y][x][channel] for SIMD. Reorder only this first dense layer at export.
    out_features, in_features = layer.weight.shape
    if in_features != 128 * 3 * 3:
        raise ValueError("unexpected fc1 shape")
    weight = layer.weight.reshape(out_features, 128, 3, 3).permute(2, 3, 1, 0)
    file.write(_blob(weight))
    file.write(_blob(layer.bias))
    return weight.numel() + layer.bias.numel()


def export_portable(model: MnistNet, path: str | Path = MODEL_FILE) -> int:
    portable = make_portable(model)
    parameter_count = sum(p.numel() for p in portable.parameters())
    with open(path, "wb") as file:
        file.write(MAGIC)
        file.write(HEADER.pack(VERSION, ARCHITECTURE_ID, CLASS_COUNT, parameter_count, IMAGE_MEAN, IMAGE_STD))
        written = 0
        written += _write_standard_conv(file, portable.stem)
        written += _write_depthwise(file, portable.dw1)
        written += _write_standard_conv(file, portable.pw1)
        written += _write_depthwise(file, portable.dw2)
        written += _write_standard_conv(file, portable.pw2)
        written += _write_depthwise(file, portable.dw3)
        written += _write_standard_conv(file, portable.pw3)
        written += _write_depthwise(file, portable.dw4)
        written += _write_standard_conv(file, portable.pw4)
        written += _write_fc1(file, portable.fc1)
        written += _write_dense(file, portable.fc2)
        written += _write_dense(file, portable.out)
    if written != parameter_count:
        raise RuntimeError(f"exported {written} parameters, expected {parameter_count}")
    return parameter_count


def _read_f16(file, count: int) -> torch.Tensor:
    raw = file.read(count * 2)
    if len(raw) != count * 2:
        raise ValueError("truncated model")
    # Expand once. PortableMnistNet intentionally executes in fp32 so Python and
    # Zig use the same numerics after deployment quantization.
    return torch.frombuffer(bytearray(raw), dtype=torch.float16).float()


def _read_standard_conv(file, layer: nn.Conv2d) -> None:
    out_channels, in_channels, kh, kw = layer.weight.shape
    weight = _read_f16(file, kh * kw * in_channels * out_channels)
    weight = weight.reshape(kh, kw, in_channels, out_channels).permute(3, 2, 0, 1)
    layer.weight.copy_(weight)
    layer.bias.copy_(_read_f16(file, out_channels))


def _read_depthwise(file, layer: nn.Conv2d) -> None:
    channels, one, kh, kw = layer.weight.shape
    if one != 1 or layer.groups != channels:
        raise ValueError("not a depthwise layer")
    weight = _read_f16(file, kh * kw * channels).reshape(kh, kw, channels).permute(2, 0, 1).unsqueeze(1)
    layer.weight.copy_(weight)
    layer.bias.copy_(_read_f16(file, channels))


def _read_dense(file, layer: nn.Linear) -> None:
    out_features, in_features = layer.weight.shape
    weight = _read_f16(file, in_features * out_features).reshape(in_features, out_features).t()
    layer.weight.copy_(weight)
    layer.bias.copy_(_read_f16(file, out_features))


def _read_fc1(file, layer: nn.Linear) -> None:
    out_features, in_features = layer.weight.shape
    if in_features != 128 * 3 * 3:
        raise ValueError("unexpected fc1 shape")
    weight = _read_f16(file, 3 * 3 * 128 * out_features).reshape(3, 3, 128, out_features)
    weight = weight.permute(3, 2, 0, 1).reshape(out_features, in_features)
    layer.weight.copy_(weight)
    layer.bias.copy_(_read_f16(file, out_features))


def load_portable(path: str | Path = MODEL_FILE) -> PortableMnistNet:
    model = PortableMnistNet().eval()
    expected_count = sum(p.numel() for p in model.parameters())
    with open(path, "rb") as file:
        if file.read(8) != MAGIC:
            raise ValueError("invalid model magic")
        raw_header = file.read(HEADER.size)
        if len(raw_header) != HEADER.size:
            raise ValueError("truncated model header")
        version, architecture, classes, count, mean, std = HEADER.unpack(raw_header)
        if (version, architecture, classes, count) != (VERSION, ARCHITECTURE_ID, CLASS_COUNT, expected_count):
            raise ValueError("incompatible model header")
        if abs(mean - IMAGE_MEAN) > 1e-6 or abs(std - IMAGE_STD) > 1e-6:
            raise ValueError("incompatible input normalization")
        with torch.no_grad():
            _read_standard_conv(file, model.stem)
            _read_depthwise(file, model.dw1)
            _read_standard_conv(file, model.pw1)
            _read_depthwise(file, model.dw2)
            _read_standard_conv(file, model.pw2)
            _read_depthwise(file, model.dw3)
            _read_standard_conv(file, model.pw3)
            _read_depthwise(file, model.dw4)
            _read_standard_conv(file, model.pw4)
            _read_fc1(file, model.fc1)
            _read_dense(file, model.fc2)
            _read_dense(file, model.out)
        if file.read(1):
            raise ValueError("model has trailing data")
    return model


def model_parameter_count() -> int:
    return sum(p.numel() for p in PortableMnistNet().parameters())
