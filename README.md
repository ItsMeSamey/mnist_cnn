# cnn

PyTorch training + fast single-threaded Zig inference for a portable MNIST digit classifier with an explicit **unknown / reject** class.

![zig](https://img.shields.io/badge/zig-0.16.0-f7a41d?logo=zig&logoColor=111)
![python](https://img.shields.io/badge/python-3.10%2B-3776ab?logo=python&logoColor=fff)
![pytorch](https://img.shields.io/badge/training-PyTorch-ee4c2c?logo=pytorch&logoColor=fff)
![license](https://img.shields.io/badge/license-AGPL--3.0-blue)

## Features

- **11 outputs:** digits `0..9` plus class `10` for unknown, ambiguous, noisy, incomplete, or non-digit input.
- **Portable graph:** PyTorch trains the model; Zig runs the exact exported graph without Python or libtorch.
- **fp16 deployment:** BatchNorm is folded, parameters are serialized as fp16, then expanded once to fp32 for the optimized Zig kernels.
- **Single-threaded CPU:** native Zig inference allocates once and reuses its workspace; prediction itself does not allocate.
- **Browser runtime:** stripped LLVM-backed WASM with SIMD128 and Zig stdlib XZ decompression. The compressed model is downloaded separately.
- **No test leakage:** `train.py` only reads the 60k MNIST training split. The official 10k test split is evaluation-only.

## Architecture

```text
28x28x1
   │
Conv5x5 1→32 + ReLU
MaxPool2
   │
DWConv3x3 32 + ReLU
Conv1x1 32→64 + ReLU
DWConv3x3 64 + ReLU
Conv1x1 64→96 + ReLU
MaxPool2
   │
DWConv3x3 96 + ReLU
Conv1x1 96→128 + ReLU
DWConv3x3 128 + ReLU
Conv1x1 128→128 + ReLU
MaxPool2
   │
Dense 1152→160 + ReLU
Dense 160→64 + ReLU
Dense 64→11
```

BatchNorm and dropout are training-only. BatchNorm is folded into the exported weights. The deployment graph contains **236,811 parameters**.

## Repository Layout

```text
.
├── build.zig                 Zig native + WASM build
├── pyproject.toml            Python package / trainer metadata
├── python/mnist_zig/         PyTorch model, trainer, evaluator
├── zig/                      Zig runtime, server, WASM/XZ loader
├── models/                   shared generated model location
└── data/                     MNIST IDX files
```

Both runtimes use the same default model path:

```text
models/mnist_reject_v4.mnz
```

## Python Training

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e .
```

Tune using a held-out subset of the **training** split:

```bash
mnist-zig-train \
  --epochs 24 \
  --validation 5000 \
  --checkpoint tune.pt \
  --output models/tune.mnz
```

Once the validation run selects epoch `N`, retrain from scratch on all 60k training examples:

```bash
mnist-zig-train \
  --epochs N \
  --validation 0 \
  --checkpoint final.pt \
  --output models/mnist_reject_v4.mnz
```

CUDA uses AMP fp16 by default while keeping optimizer/master weights in fp32. CPU training stays fp32. Deployment weights are always exported as fp16.

The reject class is synthesized from training data and generated noise only: overlapping digits, multi-digit collisions, severely damaged digits, sparse strokes, blobs, scribbles, random/periodic noise, fragments, blank/faint inputs, and related non-digit cases. Digit augmentation independently varies geometry, elastic/wave deformation, stroke width, blur/sharpening, resampling, contrast/gamma, gradients, noise, quantization, cutout, and stray strokes.

## Zig Native Runtime

Requires Zig **0.16.0**.

```bash
zig build -Doptimize=ReleaseFast
zig build test -Doptimize=ReleaseFast
./zig-out/bin/cnn
```

The evaluator defaults to `models/mnist_reject_v4.mnz` and `data/t10k-*.idx*-ubyte`. Override paths with `--model`, `--images`, and `--labels` when needed.

All executables/tests force the LLVM backend with `.use_llvm = true`.

A small local HTTP inference server is also available:

```bash
./zig-out/bin/cnn-server
```

It accepts exactly 784 grayscale bytes at `POST /predict` and returns all 11 probabilities.

## WASM Deployment

The WASM module deliberately **does not embed the model**. Build the stripped runner and separately compressed model with:

```bash
zig build wasm -Doptimize=ReleaseFast
```

Outputs:

```text
zig-out/bin/cnn.wasm
zig-out/bin/mnist_reject_v4.mnz.xz
```

The build uses Zig's LLVM backend, `.strip = true`, SIMD128, and Zig stdlib `std.compress.xz.Decompress`. The browser/host downloads the `.mnz.xz`, gives it to WASM, and the runtime validates + decompresses it before expanding fp16 weights once to fp32.

The XZ stream is deterministic and single-threaded, using settings tuned for fp16 model bytes:

```text
dict=4KiB, lc=1, lp=1, pb=0, mode=normal, nice=273, mf=bt4, depth=0
```

The host-facing ABI is intentionally small:

```text
allocate_model_buffer(n) -> staging pointer
load_model()             -> 0 on success
model_loaded()           -> 1 after successful load
image_ptr()              -> 784 writable u8 pixels
probabilities_ptr()      -> 11 f32 probabilities
predict()                -> class 0..10
class_count()            -> 11
unknown_class()          -> 10
memory                   -> exported WebAssembly memory
```

No demo HTML is shipped. The WASM runtime is intended to be embedded into your own frontend.

## Evaluation

Only evaluate the official test split after architecture, augmentation, hyperparameters, and epoch count are fixed:

```bash
mnist-zig-eval
./zig-out/bin/cnn
```

Both consume the same fp16 model and should produce matching predictions within normal f32 rounding error.

## License

AGPL-3.0. See [LICENSE](./LICENSE).
