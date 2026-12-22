"""Minimal web server for the v3 agent: POST /chat {"message": "..."}.

On boot with no checkpoint, trains TRAIN_STEPS steps (default 250). If
GITHUB_TOKEN is set, the fresh checkpoint is committed to main so the
training survives restarts (Render free has no persistent disk).
"""
import json
import os
import subprocess

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

from uk_math_wiki_agent_v3 import ask_agent, load_model, train_model

torch.set_num_threads(1)

CKPT = "checkpoints/uk_math_wiki_v3.pt"
DEVICE = "cpu"


def save_checkpoint_to_github():
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get(
        "HELLO_SUP") or os.environ.get("HELLO-SUP")
    if not token:
        print("GITHUB_TOKEN not set - checkpoint stays local only.")
        return
    repo = os.environ.get("REPO", "aleksanderthegreatf/Sup")
    remote = "https://x-access-token:" + token + "@github.com/" + repo + ".git"
    cmds = [
        ["git", "remote", "set-url", "origin", remote],
        ["git", "config", "user.name", "render-trainer"],
        ["git", "config", "user.email", "trainer@render"],
        ["git", "add", CKPT],
        ["git", "commit", "-m", "Checkpoint from Render boot-training"],
        ["git", "push", "origin", "HEAD:main"],
    ]
    for cmd in cmds:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0 and "nothing to commit" not in result.stdout:
            print("git step failed:", cmd, result.stderr[:300])
            return
    print("Checkpoint pushed to main.")


if not os.path.exists(CKPT):
    steps = int(os.environ.get("TRAIN_STEPS", "250"))
    print(f"No checkpoint found - training {steps} steps on boot...")
    train_model(CKPT, steps=steps,
                batch_size=int(os.environ.get("BATCH_SIZE", "4")),
                fetch_wiki=True)
    save_checkpoint_to_github()
else:
    print("Checkpoint found - skipping boot training.")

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
