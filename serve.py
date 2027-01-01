"""Minimal web server for the v3 agent: POST /chat {"message": "..."}.

On boot with no checkpoint, trains TRAIN_STEPS steps (default 250). If
GITHUB_TOKEN is set, the fresh checkpoint is committed to main so the
training survives restarts (Render free has no persistent disk).
"""
import json
import os
import re
import subprocess

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

from uk_math_wiki_agent_v3 import ask_agent, load_model, train_model

torch.set_num_threads(1)

CKPT = "checkpoints/uk_math_wiki_v3.pt"
DEVICE = "cpu"
PING_UA = re.compile(r"cron|uptime|monitor|ping|health", re.IGNORECASE)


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


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>UK Math Wiki Agent v3</title>
<style>
body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;
margin:0;display:flex;flex-direction:column;height:100vh}
h1{font-size:1.1rem;padding:1rem;margin:0;background:#1e293b}
#log{flex:1;overflow-y:auto;padding:1rem}
.msg{margin:.5rem 0;padding:.6rem 1rem;border-radius:10px;max-width:80%}
.you{background:#2563eb;margin-left:auto}
.bot{background:#334155}
form{display:flex;gap:.5rem;padding:1rem;background:#1e293b}
input{flex:1;padding:.7rem;border-radius:8px;border:0;background:#0f172a;
color:#e2e8f0;font-size:1rem}
button{padding:.7rem 1.2rem;border:0;border-radius:8px;background:#2563eb;
color:#fff;font-size:1rem;cursor:pointer}
button:disabled{opacity:.5}
</style></head><body>
<h1>UK English + Maths + Wikipedia Agent (v3)</h1>
<div id="log"></div>
<form id="f"><input id="m" placeholder="Ask me something..." autocomplete="off"
autofocus><button id="b">Send</button></form>
<script>
const log=document.getElementById("log"),f=document.getElementById("f"),
m=document.getElementById("m"),b=document.getElementById("b");
function add(t,cls){const d=document.createElement("div");d.className="msg "+cls;
d.textContent=t;log.appendChild(d);log.scrollTop=log.scrollHeight;return d}
f.onsubmit=async e=>{e.preventDefault();const q=m.value.trim();if(!q)return;
add(q,"you");m.value="";b.disabled=true;
const wait=add("Thinking...","bot");
try{const r=await fetch("/chat",{method:"POST",
headers:{"Content-Type":"application/json"},
body:JSON.stringify({message:q})});
const j=await r.json();wait.textContent=j.reply||j.error||"(empty response)";}
catch(err){wait.textContent="Connection error: "+err;}
b.disabled=false;m.focus();};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, bytes):
            raw = body
        elif isinstance(body, str):
            raw = body.encode()
        else:
            raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health" or PING_UA.search(self.headers.get("User-Agent", "")):
            return self._send(200, "ok", ctype="text/plain")
        if self.path == "/chat":
            return self._send(200, {"status": "ok", "agent": "uk-math-wiki-v3"})
        page = PAGE.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)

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
