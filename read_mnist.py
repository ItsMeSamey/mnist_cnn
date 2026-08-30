"""Minimal IDX loader used only for evaluating the trained model."""

from __future__ import annotations

from pathlib import Path
import struct
import numpy as np


def load_mnist(images_path: str | Path, labels_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    images_path = Path(images_path)
    labels_path = Path(labels_path)

    with images_path.open("rb") as fp:
        header = fp.read(16)
        if len(header) != 16:
            raise ValueError("truncated MNIST image header")
        magic, count, rows, cols = struct.unpack(">IIII", header)
        if magic != 2051 or rows != 28 or cols != 28:
            raise ValueError("invalid or unsupported MNIST image file")
        data = fp.read()
        if len(data) != count * rows * cols:
            raise ValueError("truncated MNIST image data")
        images = np.frombuffer(data, dtype=np.uint8).reshape(count, rows, cols)

    with labels_path.open("rb") as fp:
        header = fp.read(8)
        if len(header) != 8:
            raise ValueError("truncated MNIST label header")
        magic, label_count = struct.unpack(">II", header)
        if magic != 2049 or label_count != count:
            raise ValueError("invalid or incompatible MNIST label file")
        data = fp.read()
        if len(data) != count:
            raise ValueError("truncated MNIST label data")
        labels = np.frombuffer(data, dtype=np.uint8)

    return images, labels
