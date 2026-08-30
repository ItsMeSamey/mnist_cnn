from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from model import CLASS_COUNT, MODEL_FILE, UNKNOWN_CLASS, load_portable
from read_mnist import load_mnist


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the exported Zig-compatible model on the official MNIST test split")
    parser.add_argument("--model", default=MODEL_FILE)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--batch-size and --threads must be positive")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    images_np, labels_np = load_mnist(args.data_dir / "t10k-images.idx3-ubyte", args.data_dir / "t10k-labels.idx1-ubyte")
    images = torch.from_numpy(images_np.copy()).unsqueeze(1).float().div_(255.0)
    labels = torch.from_numpy(labels_np.astype("int64", copy=False))
    model = load_portable(args.model).eval()
    matrix = torch.zeros((10, CLASS_COUNT), dtype=torch.int64)

    start = time.perf_counter()
    with torch.inference_mode():
        for begin in range(0, len(images), args.batch_size):
            end = min(begin + args.batch_size, len(images))
            guesses = model(images[begin:end]).argmax(1)
            pairs = labels[begin:end] * CLASS_COUNT + guesses
            matrix += torch.bincount(pairs, minlength=10 * CLASS_COUNT).reshape(10, CLASS_COUNT)
    elapsed = time.perf_counter() - start

    correct = int(sum(matrix[d, d] for d in range(10)))
    rejected = int(matrix[:, UNKNOWN_CLASS].sum())
    print(matrix.numpy())
    print(f"correct={correct}/{len(images)} accuracy={correct/len(images):.4%}")
    print(f"false_reject={rejected}/{len(images)} rate={rejected/len(images):.4%}")
    print(f"inference={elapsed:.3f}s images_per_second={len(images)/elapsed:.0f}")


if __name__ == "__main__":
    main()
