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

This installs `mnist-zig-train` and `mnist-zig-eval`. The Python files can still be executed directly.

Expected dataset layout:

```text
dataset/
  train-images.idx3-ubyte
  train-labels.idx1-ubyte
  t10k-images.idx3-ubyte
  t10k-labels.idx1-ubyte
```

## 1. Tune on a held-out part of the training split

```bash
mnist-zig-train \
  --epochs 24 \
  --validation 5000 \
  --checkpoint tune.pt \
  --output tune.mnz
```

Model selection reports:

- clean held-out digit accuracy
- clean-digit false-reject rate
- deterministic synthetic-reject accuracy

The synthetic validation rejects are generated only from the held-out **training** examples. No official test images are used for epoch selection or augmentation tuning.

The trainer prints the best epoch and a final-training hint.

## 2. Retrain from scratch on all 60k training images

If tuning chooses epoch `N`:

```bash
mnist-zig-train \
  --epochs N \
  --validation 0 \
  --checkpoint final.pt \
  --output ../zig/mnist_reject_v3.mnz
```

This is the model to deploy. Do not resume the validation run for this step: retraining from scratch lets the final model use all 60k training examples.

CUDA is selected automatically when available. `--no-amp` disables mixed precision. `--resume` resumes an interrupted checkpoint with the exact same training configuration.

`--max-steps-per-epoch` exists only for quick pipeline/debug probes; do not use it for the final model.

## 3. Evaluate once on the official test split

Python:

```bash
mnist-zig-eval --model ../zig/mnist_reject_v3.mnz
```

Zig:

```bash
cd ../zig
zig build -Doptimize=ReleaseFast
./zig-out/bin/cnn --model mnist_reject_v3.mnz
```

Both runtimes consume the same versioned `.mnz` file. BatchNorm is folded into f32 weights during export, and dropout is removed.

## Browser deployment

The sibling Zig project owns the browser runtime. After exporting the final model, build the self-contained WASM artifact there:

```bash
cd ../zig
zig build wasm -Doptimize=ReleaseFast -Dmodel=mnist_reject_v3.mnz
python3 -m http.server 8000 -d zig-out/bin
```

`cnn.wasm` contains the model itself, so the showcase does not require a Python inference server.
