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

BatchNorm and dropout exist only in PyTorch training. BatchNorm is folded before export. The deployment file stores **236,811 fp16 parameters**. Zig expands them once to fp32 at load time, then all hot inference kernels remain fp32/SIMD. This halves the raw model transfer/storage size without relying on slow or inconsistently-supported browser fp16 arithmetic.

Native inference keeps the expanded model and two reusable activation buffers in one heap allocation. Prediction itself allocates nothing.

## Build

```bash
zig build -Doptimize=ReleaseFast
zig build test -Doptimize=ReleaseFast
```

All executable/test targets force Zig 0.16's LLVM backend (`.use_llvm = true`). The browser root module is also built with `.strip = true`.

## Browser WASM

The WASM module does **not** embed the model. The build emits a small runner and a separately downloadable XZ-compressed fp16 model:

```bash
zig build wasm -Doptimize=ReleaseFast -Dmodel=mnist_reject_v4.mnz
```

Outputs:

```text
zig-out/bin/cnn.wasm
zig-out/bin/demo.html
zig-out/bin/mnist_reject_v4.mnz.xz
```

`cnn.wasm` is stripped, built with Zig's LLVM backend, and uses Zig stdlib's `std.compress.xz.Decompress`. The browser downloads the `.mnz.xz`, copies it into the exported staging buffer, and WASM validates/decompresses it before expanding fp16 weights to the fp32 runtime model.

The build uses an XZ/LZMA2 configuration tuned for the byte structure of fp16 weights:

```text
dict=4KiB, lc=1, lp=1, pb=0, mode=normal, nice=273, mf=bt4, depth=0
```

On the representative fp16 model this is about 5.7% smaller than `xz -9e`; searching larger dictionaries, all legal `lc/lp/pb` combinations, delta filters, and the available match finders did not beat it. Compression is single-threaded and deterministic. CRC32 is retained in the XZ stream.

Serve the output directory rather than opening the page with `file://`:

```bash
python3 -m http.server 8000 -d zig-out/bin
```

Then open `http://127.0.0.1:8000/`. Inference is entirely client-side.

The WASM ABI is intentionally small:

```text
allocate_model_buffer(n)     -> temporary writable staging pointer
load_model()                 -> 0 on successful XZ decode/model load; nonzero on validation failure
model_loaded()               -> 1 after successful load
image_ptr()                  -> pointer to 784 writable u8 pixels
probabilities_ptr()          -> pointer to 11 f32 probabilities
predict()                    -> predicted class 0..10
class_count()                -> 11
unknown_class()              -> 10
serialized_model_bytes()     -> uncompressed fp16 .mnz byte count
memory                       -> exported WebAssembly memory
```

## Evaluate

Train/export `mnist_reject_v4.mnz` from the Python project, then:

```bash
./zig-out/bin/cnn --model mnist_reject_v4.mnz
```

The evaluator only reads the official 10k MNIST test split and prints a `10 x 11` confusion matrix. Column 10 is the false-reject count.

## Native HTTP API

```bash
./zig-out/bin/cnn-server --model mnist_reject_v4.mnz
```

It accepts exactly 784 image bytes at `/predict` and returns all 11 probabilities. The browser showcase uses WASM instead.
