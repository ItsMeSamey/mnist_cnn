# Models

Generated deployment models live here.

- `mnist_reject_v4.mnz` is the fp16 portable model exported by the PyTorch trainer.
- `zig build wasm` reads that model and emits `zig-out/bin/mnist_reject_v4.mnz.xz` beside the stripped WASM runner.

Model binaries are intentionally ignored by Git. Train/export them locally.
