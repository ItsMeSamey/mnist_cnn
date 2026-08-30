# PyTorch trainer for the Zig MNIST + reject model

PyTorch is used for training. The exported graph is intentionally constrained to operations implemented by the single-threaded Zig runtime.

The classifier has 11 outputs:

- `0..9`: one recognizable digit
- `10`: **unknown / reject**

The reject class is synthesized only from the official **60k training split**. It includes 2-3 overlapping different digits, displaced overlaps of the same digit, multiple adjacent digits, heavily destroyed digits, white/binary noise, sparse pixels, random blobs, scribbles, tiny digit fragments, periodic textures, and blank/faint inputs.

The official 10k MNIST test split is never opened by `train.py`.

## Install

The project is packaged with `pyproject.toml`:

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e .
```

This installs `mnist-zig-train` and `mnist-zig-eval`.

Expected dataset layout:

```text
dataset/
  train-images.idx3-ubyte
  train-labels.idx1-ubyte
  t10k-images.idx3-ubyte
  t10k-labels.idx1-ubyte
```

## Precision

CUDA training uses PyTorch AMP fp16 by default: expensive forward/backward operations run in fp16 where safe while optimizer/master weights remain fp32 for stability. CPU training remains fp32 because CPU fp16 is generally slower.

Regardless of training device, the deployment exporter quantizes the folded model to **fp16**. Python and Zig expand that fp16 representation to fp32 once at load time and execute the same fp32 inference graph. This keeps the model small without sacrificing the optimized Zig inference path.

Use `--no-amp` only if a CUDA device has mixed-precision problems.

## 1. Tune on a held-out part of the training split

```bash
mnist-zig-train \
  --epochs 24 \
  --validation 5000 \
  --checkpoint tune.pt \
  --output tune.mnz
```

Model selection reports clean held-out digit accuracy, clean-digit false-reject rate, and deterministic synthetic-reject accuracy. Synthetic validation rejects are generated only from held-out **training** examples. No official test images are used for epoch selection or augmentation tuning.

## 2. Retrain from scratch on all 60k training images

If tuning chooses epoch `N`:

```bash
mnist-zig-train \
  --epochs N \
  --validation 0 \
  --checkpoint final.pt \
  --output ../zig/mnist_reject_v4.mnz
```

Do not resume the validation run for this step. Retraining from scratch lets the final model use all 60k training examples.

`--resume` resumes an interrupted checkpoint with the exact same training configuration. `--max-steps-per-epoch` is only for quick pipeline/debug probes and should not be used for the final model.

## 3. Evaluate once on the official test split

Python:

```bash
mnist-zig-eval --model ../zig/mnist_reject_v4.mnz
```

Zig:

```bash
cd ../zig
zig build -Doptimize=ReleaseFast
./zig-out/bin/cnn --model mnist_reject_v4.mnz
```

Both runtimes consume the same versioned fp16 `.mnz` file.

## Browser deployment

The Zig project owns the browser runtime and XZ packaging:

```bash
cd ../zig
zig build wasm -Doptimize=ReleaseFast -Dmodel=mnist_reject_v4.mnz
python3 -m http.server 8000 -d zig-out/bin
```

The browser downloads `cnn.wasm` and `mnist_reject_v4.mnz.xz` separately. The WASM module uses Zig stdlib XZ decompression, expands fp16 weights once, and runs inference locally.
