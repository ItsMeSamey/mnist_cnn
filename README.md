# cnn

PyTorch training, Zig inference, and Zig/WASM browser inference for an MNIST classifier with 11 outputs: digits `0..9` plus unknown/reject.

## Build

Requires Zig 0.16.0.

```bash
zig build -Doptimize=ReleaseFast
zig build test -Doptimize=ReleaseFast
zig build wasm -Doptimize=ReleaseFast
```

The WASM build emits a self-contained `zig-out/bin/cnn.wasm` with `models/cnn.mnz` embedded at compile time. The browser only loads the WASM module; there is no model upload ABI, HTTP server, or compressed-model/XZ path.

## Inference

Input is a 28x28 row-major grayscale image, exactly 784 bytes.

```bash
# plain inference
./zig-out/bin/cnn predict --input image.raw

# apply one training transform, then infer
./zig-out/bin/cnn predict --input image.raw --transform blur --seed 7

# list supported transforms
./zig-out/bin/cnn transforms
```

Zig exposes only the transformations used by Python `augment_digits()`:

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

The Zig implementation mirrors the Python probabilities, ranges, interpolation/padding behavior, clamping, rounding, and clean-image path. Transformed images stay as float data for inference instead of being requantized to bytes.

## Multi-variation eval / benchmark

Generate multiple independent `augment_digits()` variants, average their probability vectors, then make one final prediction:

```bash
./zig-out/bin/cnn predict --input image.raw --variations 100 --seed 7
./zig-out/bin/cnn predict --input image.raw --variations 100 --seed 7 --results
```

Evaluate MNIST directly, or use test-time augmentation where each image gets one prediction from the mean probabilities of its generated variations:

```bash
./zig-out/bin/cnn eval
./zig-out/bin/cnn eval --variations 4 --seed 7
./zig-out/bin/cnn eval --variations 4 --seed 7 --results
```

`--results` emits each variation's probabilities and the final averaged probabilities. Accuracy is measured once per original image; benchmark output also reports the total inference count.

## Result

```text
~/projects/python/mnist_cnn ❯❯ uv run mnist-zig-eval
[[ 980    0    0    0    0    0    0    0    0    0    0]
 [   0 1134    0    0    0    0    0    1    0    0    0]
 [   2    0 1029    0    0    0    0    1    0    0    0]
 [   0    0    0 1007    0    3    0    0    0    0    0]
 [   1    0    1    0  976    0    0    0    1    3    0]
 [   1    0    0    3    0  886    2    0    0    0    0]
 [   4    2    1    0    1    1  948    0    1    0    0]
 [   0    1    4    0    0    0    0 1023    0    0    0]
 [   0    0    1    0    1    1    0    1  967    3    0]
 [   0    0    0    0    8    3    0    2    3  993    0]]
correct=9943/10000 accuracy=99.4300%
false_reject=0/10000 rate=0.0000%
inference=3.734s images_per_second=2678
```

## Training

```bash
python3 -m pip install -e .
mnist-zig-train --epochs 24 --validation 5000 --output models/cnn.mnz
```

## License

AGPL-3.0. See `LICENSE`.
