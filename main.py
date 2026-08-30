from __future__ import annotations

import argparse
import time
from inference import Model, np
from read_mnist import load_mnist


def print_results(matrix: np.ndarray) -> None:
    correct = int(np.trace(matrix))
    total = int(matrix.sum())
    print(matrix)
    print(f"correct={correct}/{total} accuracy={correct / total:.4%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the trained MNIST model")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    model = Model()
    images, labels = load_mnist("dataset/t10k-images.idx3-ubyte", "dataset/t10k-labels.idx1-ubyte")
    matrix = np.zeros((10, 10), dtype=np.uint32)

    start = time.perf_counter()
    for begin in range(0, len(images), args.batch_size):
        end = min(begin + args.batch_size, len(images))
        scores = model.predict_batch(images[begin:end])
        guesses = np.argmax(scores, axis=1)
        np.add.at(matrix, (labels[begin:end], guesses), 1)
    elapsed = time.perf_counter() - start

    print_results(matrix)
    print(f"inference={elapsed:.3f}s images_per_second={len(images) / elapsed:.0f}")
    print(f"f32_parameter_bytes={model.parameter_bytes}")


if __name__ == "__main__":
    main()
