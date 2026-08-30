# MNIST CNN in Zig

Single-threaded CPU implementation of the trained 99.24% MNIST model. The inference path is specialized for this network and runs with f32 parameters while remaining compatible with the existing f64 `.cnn` model file.

Requires **Zig 0.16.0**.

## Evaluate

```bash
zig build -Doptimize=ReleaseFast
./zig-out/bin/cnn --test
```

The default mode is also evaluation, so `./zig-out/bin/cnn` is equivalent.

The fast runtime:

- loads f64 parameters directly into the f32 inference layout without retaining a second full model copy;
- uses one heap allocation for model parameters plus reusable inference workspace;
- vectorizes the parallel convolution branches and dense dot products;
- performs no allocation per image;
- stays single-threaded and CPU-only.

## Train

Start from a fresh initialization:

```bash
./zig-out/bin/cnn --train
```

Continue from the existing model:

```bash
./zig-out/bin/cnn --continue
```

Training uses bounded augmentation: each selected source image produces 3 to 6 distinct randomized transforms instead of potentially expanding by roughly half of every transform type. Available transforms include translation, rotation, isotropic and anisotropic scaling, shear, combined affine warps, perspective, radial, wave and smooth elastic distortion, blur, motion blur, sharpening, dilation, erosion, intensity/gamma changes, noise, and cutout.

## Demo server

```bash
zig build serve -Doptimize=ReleaseFast
```

Then open `demo.html`. The server listens on `127.0.0.1:5000` and accepts a 784-byte image at `POST /predict`.

## Tests

```bash
zig build test
```
