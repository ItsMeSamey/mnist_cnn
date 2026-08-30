"""Small inference-only runtime for the trained MNIST model."""

from __future__ import annotations

import os
from pathlib import Path

# Keep NumPy/BLAS single-threaded. Set these before importing NumPy.
for _name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

import numpy as np

MODEL_HASH = "284926022fc8da7df328b6a60eaf2b31"
MODEL_BIN = f"model_{MODEL_HASH}.cnn"
PARAMETER_COUNT = 130_060


def _prelu_inplace(x: np.ndarray) -> np.ndarray:
    np.copyto(x, x * np.float32(0.125), where=x < 0)
    return x


class Model:
    """Fixed-architecture f32 runtime for the supplied Zig model."""

    def __init__(self, directory: str | os.PathLike[str] = ".") -> None:
        values = np.fromfile(Path(directory) / MODEL_BIN, dtype="<f8")
        if values.size != PARAMETER_COUNT:
            raise ValueError(
                f"invalid model: expected {PARAMETER_COUNT * 8} bytes, "
                f"got {values.nbytes}"
            )

        cursor = 0

        def take(shape: tuple[int, ...]) -> np.ndarray:
            nonlocal cursor
            count = int(np.prod(shape))
            end = cursor + count
            if end > values.size:
                raise ValueError("truncated model")
            out = values[cursor:end].astype(np.float32).reshape(shape)
            cursor = end
            return out

        conv1_filter = np.empty((10, 4, 4), dtype=np.float32)
        conv1_bias = np.empty(10, dtype=np.float32)
        conv2_filter = np.empty((10, 2, 2), dtype=np.float32)
        conv2_bias = np.empty(10, dtype=np.float32)
        self.branch_dense1_w = np.empty((10, 49, 196), dtype=np.float32)
        self.branch_dense1_b = np.empty((10, 49), dtype=np.float32)
        self.branch_dense2_w = np.empty((10, 10, 49), dtype=np.float32)
        self.branch_dense2_b = np.empty((10, 10), dtype=np.float32)

        # Serialized order matches the Zig model: ten parallel branches, then
        # the five top-level dense layers.
        for branch in range(10):
            conv1_filter[branch] = take((4, 4))
            conv1_bias[branch] = take((1,))[0]
            conv2_filter[branch] = take((2, 2))
            conv2_bias[branch] = take((1,))[0]
            self.branch_dense1_w[branch] = take((49, 196))
            self.branch_dense1_b[branch] = take((49,))
            self.branch_dense2_w[branch] = take((10, 49))
            self.branch_dense2_b[branch] = take((10,))

        self.conv1_filter = conv1_filter
        self.conv1_bias = conv1_bias
        self.conv2_filter = conv2_filter
        self.conv2_bias = conv2_bias

        top_shapes = (
            ((100, 100), (100,)),
            ((100, 100), (100,)),
            ((50, 100), (50,)),
            ((50, 50), (50,)),
            ((10, 50), (10,)),
        )
        self.top_w = []
        self.top_b = []
        for weight_shape, bias_shape in top_shapes:
            self.top_w.append(take(weight_shape))
            self.top_b.append(take(bias_shape))
        if cursor != values.size:
            raise ValueError("model contains trailing parameters")

    @property
    def parameter_bytes(self) -> int:
        return PARAMETER_COUNT * np.dtype(np.float32).itemsize

    def predict_batch(self, images: np.ndarray) -> np.ndarray:
        """Return class probabilities for [N,28,28] or [28,28] images."""
        images = np.asarray(images)
        if images.ndim == 2:
            images = images[None, ...]
        if images.ndim != 3 or images.shape[1:] != (28, 28):
            raise ValueError(f"expected [N,28,28] or [28,28], got {images.shape}")

        if images.dtype == np.float32:
            x = images
        else:
            x = images.astype(np.float32) * np.float32(1.0 / 255.0)
        batch = x.shape[0]

        padded = np.zeros((batch, 31, 31), dtype=np.float32)
        padded[:, 2:30, 2:30] = x
        conv1 = np.empty((batch, 28, 28, 10), dtype=np.float32)
        conv1[...] = self.conv1_bias
        for fy in range(4):
            for fx in range(4):
                conv1 += padded[:, fy : fy + 28, fx : fx + 28, None] * self.conv1_filter[:, fy, fx]
        _prelu_inplace(conv1)

        padded2 = np.zeros((batch, 29, 29, 10), dtype=np.float32)
        padded2[:, 1:29, 1:29] = conv1
        conv2 = np.empty((batch, 14, 14, 10), dtype=np.float32)
        conv2[...] = self.conv2_bias
        for fy in range(2):
            for fx in range(2):
                conv2 += padded2[:, fy : fy + 28 : 2, fx : fx + 28 : 2, :] * self.conv2_filter[:, fy, fx]
        _prelu_inplace(conv2)

        branch_in = conv2.transpose(0, 3, 1, 2).reshape(batch, 10, 196)
        hidden = np.empty((batch, 10, 49), dtype=np.float32)
        branch_out = np.empty((batch, 10, 10), dtype=np.float32)
        for branch in range(10):
            hidden[:, branch] = branch_in[:, branch] @ self.branch_dense1_w[branch].T
            hidden[:, branch] += self.branch_dense1_b[branch]
        _prelu_inplace(hidden)
        for branch in range(10):
            branch_out[:, branch] = hidden[:, branch] @ self.branch_dense2_w[branch].T
            branch_out[:, branch] += self.branch_dense2_b[branch]
        _prelu_inplace(branch_out)

        out = branch_out.reshape(batch, 100)
        for weights, biases in zip(self.top_w[:-1], self.top_b[:-1]):
            out = out @ weights.T
            out += biases
            _prelu_inplace(out)

        out = out @ self.top_w[-1].T
        out += self.top_b[-1]
        np.square(out, out=out)
        out /= np.sum(out, axis=1, keepdims=True)
        return out

    def predict(self, image: np.ndarray) -> np.ndarray:
        return self.predict_batch(image)[0]

    def classify(self, image: np.ndarray) -> int:
        return int(np.argmax(self.predict(image)))
