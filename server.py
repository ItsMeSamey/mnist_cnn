from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

from model import MODEL_FILE, UNKNOWN_CLASS, load_portable

MODEL = None


class Handler(BaseHTTPRequestHandler):
    def _headers(self, status: int, length: int, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.end_headers()

    def do_OPTIONS(self) -> None:
        self._headers(200, 0)

    def do_POST(self) -> None:
        if self.path != "/predict":
            self.send_error(404)
            return
        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            content_length = -1
        if content_length != 784:
            payload = b'{"error":"expected exactly 784 bytes"}'
            self._headers(400, len(payload))
            self.wfile.write(payload)
            return

        raw = self.rfile.read(784)
        if len(raw) != 784:
            payload = b'{"error":"truncated request body"}'
            self._headers(400, len(payload))
            self.wfile.write(payload)
            return

        image = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(1, 1, 28, 28).float().div_(255.0)
        assert MODEL is not None
        with torch.inference_mode():
            probabilities = torch.softmax(MODEL(image), dim=1)[0]
        prediction = int(probabilities.argmax())
        payload = json.dumps(
            {
                "percentages": probabilities.tolist(),
                "prediction": prediction,
                "label": "unknown" if prediction == UNKNOWN_CLASS else "digit",
            },
            separators=(",", ":"),
        ).encode()
        self._headers(200, len(payload))
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    global MODEL
    parser = argparse.ArgumentParser(description="Serve the exported MNIST/reject model")
    parser.add_argument("--model", default=MODEL_FILE)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    MODEL = load_portable(args.model).eval()
    server = HTTPServer((args.host, args.port), Handler)
    print(f"http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
