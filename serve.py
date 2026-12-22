"""Minimal web server for the v3 agent: POST /chat {\"message\": \"...\"}."""
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

from uk_math_wiki_agent_v3 import ask_agent, load_model, train_model

CKPT = "checkpoints/uk_math_wiki_v3.pt"
DEVICE = "cpu"

if not os.path.exists(CKPT):
    print("No checkpoint found - training one first (100 steps)...")
    train_model(CKPT, steps=100, fetch_wiki=True)

model, tok = load_model(CKPT, DEVICE)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._send(200, {"status": "ok", "agent": "uk-math-wiki-v3"})

    def do_POST(self):
        if self.path != "/chat":
            return self._send(404, {"error": "use POST /chat"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            message = json.loads(self.rfile.read(length)).get("message", "")
            self._send(200, {"reply": ask_agent(model, tok, str(message))})
        except Exception as exc:
            self._send(500, {"error": str(exc)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"Serving v3 agent on :{port}")
    HTTPServer(("0.0.0.0", port), Handler).serve_forever()
