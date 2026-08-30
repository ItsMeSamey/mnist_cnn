# MNIST CNN inference (Python)

Inference-only Python runtime for the trained model shared with the Zig implementation. Training, backpropagation, augmentation, and generic layer machinery were removed deliberately.

Requirements: Python 3.10+ and NumPy.

## Evaluate on MNIST

```bash
python3 main.py
```

The packed `.cnn` parameter stream is read directly and converted from f64 to f32 once at startup. No layout JSON or training code is required. Inference is CPU-only and BLAS thread counts are forced to one.

## Demo server

```bash
python3 server.py
```

Open `demo.html`, which posts a 28x28 byte image to `http://127.0.0.1:5000/predict`.
