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

The model contains **236,811 f32 parameters**. The runtime is one heap allocation containing the model and two reusable activation buffers. Prediction performs no allocation and uses SIMD across channels/output neurons.

## Build

```bash
zig build -Doptimize=ReleaseFast
zig build test -Doptimize=ReleaseFast
```

## Evaluate

Train/export `mnist_reject_v3.mnz` from the Python project, copy or reference it here, then:

```bash
./zig-out/bin/cnn --model mnist_reject_v3.mnz
```

The evaluator only reads the official 10k MNIST test split and prints a `10 x 11` confusion matrix. Column 10 is the false-reject count.

## Demo server

```bash
./zig-out/bin/cnn-server --model mnist_reject_v3.mnz
```

Open `demo.html`. It performs live 28x28 canonicalization in the browser and POSTs exactly 784 bytes to `/predict` (or `http://127.0.0.1:5000/predict` when opened as a local file). The UI displays `?` when class 10 wins.
