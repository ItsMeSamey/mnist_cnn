# MNIST + reject classifier in Zig

Single-threaded CPU inference for the PyTorch-trained model in the sibling Python project. Requires **Zig 0.16.0**.

The model has 11 outputs: digits `0..9` and class `10` = **unknown / reject**. The reject class is trained on overlapping same/different digits, multiple digits, destroyed digits, strong noise, sparse pixels, blobs, scribbles, fragments, textures, and blank/faint input.

## Architecture

The exported inference graph is deliberately small and fixed:

```text
28x28x1
  Conv5x5 1->32 + ReLU
  MaxPool2
  DWConv3x3 32 + ReLU
  Conv1x1 32->64 + ReLU
  DWConv3x3 64 + ReLU
  Conv1x1 64->96 + ReLU
  MaxPool2
  DWConv3x3 96 + ReLU
  Conv1x1 96->128 + ReLU
  DWConv3x3 128 + ReLU
  Conv1x1 128->128 + ReLU
  MaxPool2
  Dense 1152->160 + ReLU
  Dense 160->64 + ReLU
  Dense 64->11
  Softmax
```

BatchNorm and dropout exist only in PyTorch training. BatchNorm is folded into the exported f32 weights. Zig performs only convolution, depthwise convolution, pointwise convolution, max-pool, ReLU, dense, and softmax.

The model contains **236,811 f32 parameters**. Native inference keeps the loaded model and two reusable activation buffers in one heap allocation. Prediction performs no allocation and uses SIMD across channels/output neurons. The serialized parameter payload has the exact ABI layout of `FastModel`, which lets the WASM build use embedded weights in-place without copying them.

## Build

```bash
zig build -Doptimize=ReleaseFast
zig build test -Doptimize=ReleaseFast
```


## Browser WASM

The `wasm` build target embeds the complete `.mnz` model into `cnn.wasm`. The model bytes occur only once in the module; inference addresses the embedded f32 payload directly and allocates only the reusable activation workspace. WebAssembly SIMD128 is enabled.

```bash
zig build wasm -Doptimize=ReleaseFast -Dmodel=mnist_reject_v3.mnz
```

This writes:

```text
zig-out/bin/cnn.wasm
zig-out/bin/demo.html
```

Serve that directory rather than opening the page with `file://`:

```bash
python3 -m http.server 8000 -d zig-out/bin
```

Then open `http://127.0.0.1:8000/`. The demo runs inference entirely in the browser; it does not POST images to a server.

The WASM ABI is intentionally tiny:

```text
image_ptr()          -> pointer to 784 writable u8 pixels
probabilities_ptr()  -> pointer to 11 f32 probabilities
predict()            -> predicted class 0..10
class_count()        -> 11
unknown_class()      -> 10
model_bytes()        -> embedded .mnz byte count
memory               -> exported WebAssembly memory
```

## Evaluate

Train/export `mnist_reject_v3.mnz` from the Python project, copy or reference it here, then:

```bash
./zig-out/bin/cnn --model mnist_reject_v3.mnz
```

The evaluator only reads the official 10k MNIST test split and prints a `10 x 11` confusion matrix. Column 10 is the false-reject count.

## Native HTTP API

The native server remains available for non-WASM clients:

```bash
./zig-out/bin/cnn-server --model mnist_reject_v3.mnz
```

It accepts exactly 784 image bytes at `/predict` and returns all 11 probabilities. The browser showcase uses the WASM path above instead.
