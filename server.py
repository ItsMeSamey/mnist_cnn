from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from inference import Model, np

MODEL = Model()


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

        image = np.frombuffer(raw, dtype=np.uint8).reshape(28, 28)
        scores = MODEL.predict(image)
        prediction = int(np.argmax(scores))
        payload = json.dumps(
            {"percentages": scores.tolist(), "prediction": prediction},
            separators=(",", ":"),
        ).encode()
        self._headers(200, len(payload))
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    server = HTTPServer(("127.0.0.1", 5000), Handler)
    print("http://127.0.0.1:5000")
    server.serve_forever()


if __name__ == "__main__":
    main()
