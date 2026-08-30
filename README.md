# cnn

PyTorch training and Zig inference for a portable MNIST digit classifier with an explicit **unknown / reject** class.

## What is here

- PyTorch training/export code.
- A single-threaded native Zig inference CLI.
- A stripped Zig/WASM inference runtime for browser use.
- The same digit augmentation operations in Zig that `augment_digits()` uses during Python training.

## Model

The network has 11 outputs: digits `0..9` and class `10` for unknown/reject input. Python trains and exports fp16 parameters in the portable `.mnz` format. Zig expands those parameters to fp32 once and reuses a fixed inference workspace.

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

## Build

Requires Zig 0.16.0.

```bash
zig build -Doptimize=ReleaseFast
zig build test -Doptimize=ReleaseFast
zig build wasm -Doptimize=ReleaseFast
```

The WASM build emits only:

```text
zig-out/bin/cnn.wasm
```

The host downloads the raw `.mnz` model and copies it into the model staging buffer.

## Native CLI

A raw input image is exactly 784 row-major grayscale bytes.

Direct inference:

```bash
./zig-out/bin/cnn predict --input image.raw
```

Apply one training transform, then infer the resulting float image without quantizing it back to u8:

```bash
./zig-out/bin/cnn predict --input image.raw --transform blur --seed 7
```

List the only supported transformations:

```bash
./zig-out/bin/cnn transforms
```

They correspond to the operations in Python `augment_digits()`:

```text
affine
elastic
wave
perspective_like
morphology
blur
motion_blur
sharpen
downsample
photometric
gradient
gaussian_speckle_noise
impulse_noise
quantize
threshold
cutout
stray_line
augment_digits
```

`augment_digits` is the complete stochastic Python `augment_digits()` path, including its probabilities, parameter ranges, clamping, and 12% clean-image path. Zig does not expose unrelated image transformations.

## Multi-variation benchmark

Generate several training-style variations of one image, infer every variation, and return aggregate timing/results:

```bash
./zig-out/bin/cnn predict --input image.raw --variations 100 --seed 7
```

Add `--results` for JSONL output for every generated variation before the aggregate result:

```bash
./zig-out/bin/cnn predict --input image.raw --variations 100 --seed 7 --results
```

The official MNIST test split can be evaluated directly:

```bash
./zig-out/bin/cnn eval
```

Or evaluated after generating `N` independent `augment_digits()` variations for every test image:

```bash
./zig-out/bin/cnn eval --variations 4 --seed 7
./zig-out/bin/cnn eval --variations 4 --seed 7 --results
```

The summary includes total evaluations, accuracy, reject rate, elapsed nanoseconds, and nanoseconds per evaluated variation.

## WASM ABI

The browser runtime uses the same Zig model and augmentation modules as the native executable.

```text
allocate_model_buffer(n)       -> staging pointer; n must equal serialized_model_bytes()
load_model()                   -> 0 on success
model_loaded()                 -> 1 after successful load
image_ptr()                    -> 784 writable u8 pixels
transformed_image_ptr()        -> 784 f32 transformed pixels
probabilities_ptr()            -> 11 f32 probabilities
predict()                      -> direct prediction
transform_predict(id, lo, hi)  -> apply one training transform and predict
variation_predict(lo, hi, n)   -> apply `augment_digits()` variation n and predict
transform_count()              -> number of transform enum values
class_count()                  -> 11
unknown_class()                -> 10
serialized_model_bytes()       -> exact raw .mnz byte count
memory                         -> exported WebAssembly memory
```

## Python training

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e .
mnist-zig-train --epochs 24 --validation 5000 --output models/cnn.mnz
```

Training only uses the official 60k training split. The 10k test split remains evaluation-only.

## License

AGPL-3.0. See `LICENSE`.
