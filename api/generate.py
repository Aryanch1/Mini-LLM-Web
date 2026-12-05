"""Vercel serverless function: generate Shakespeare-style text.

Runs the trained Mini LLM (exported to ONNX) with onnxruntime + numpy only.
No PyTorch at runtime, which keeps the deployment small enough for Vercel's
serverless size limit.

POST /api/generate
  JSON in:  {"prompt": "ROMEO:", "temperature": 0.8, "max_chars": 500}
  JSON out: {"text": "ROMEO: ..."}

Sampling matches the model's own generator: temperature scaling, top-k 40,
one character at a time, context window of the last block_size tokens.
"""

import json
import os
from http.server import BaseHTTPRequestHandler

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))


def _find(filename):
    """Locate a project file whether we run locally or inside Vercel."""
    candidates = [
        os.path.join(HERE, filename),
        os.path.join(HERE, "..", filename),
        os.path.join(os.getcwd(), filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(filename)


def _model_path():
    """Find model.onnx locally, or fetch it from the GitHub release once.

    The file is about 40 MB, too large for a normal git upload, so it is
    hosted as a release asset. On Vercel the first (cold) request downloads
    it into /tmp and later requests in the same instance reuse it.
    """
    try:
        return _find("model.onnx")
    except FileNotFoundError:
        import urllib.request

        cached = os.path.join("/tmp", "model.onnx")
        if not os.path.exists(cached):
            url = (
                "https://github.com/Aryanch1/Mini-LLM-Web"
                "/releases/download/v1.0.0/model.onnx"
            )
            urllib.request.urlretrieve(url, cached)
        return cached


with open(_find("model_meta.json")) as f:
    META = json.load(f)

CHARS = META["chars"]
BLOCK_SIZE = int(META["block_size"])
STOI = {ch: i for i, ch in enumerate(CHARS)}
ITOS = {i: ch for ch, i in STOI.items()}

SESSION = ort.InferenceSession(
    _model_path(), providers=["CPUExecutionProvider"]
)

TOP_K = 40
MAX_CHARS_CAP = 600


def generate_text(prompt, temperature=0.8, max_chars=500, rng=None):
    """Continue `prompt` for up to `max_chars` new characters."""
    temperature = float(min(max(temperature, 0.05), 2.0))
    max_chars = int(min(max(max_chars, 1), MAX_CHARS_CAP))
    rng = rng or np.random.default_rng()

    ids = [STOI[ch] for ch in prompt if ch in STOI]
    if not ids:
        raise ValueError("Prompt has no characters the model knows.")

    for _ in range(max_chars):
        window = ids[-BLOCK_SIZE:]
        x = np.array([window], dtype=np.int64)
        logits = SESSION.run(["logits"], {"input_ids": x})[0]
        next_logits = logits[0, -1, :] / temperature
        if TOP_K is not None and TOP_K < next_logits.size:
            kth = np.partition(next_logits, -TOP_K)[-TOP_K]
            next_logits = np.where(next_logits < kth, -np.inf, next_logits)
        next_logits = next_logits - np.max(next_logits)
        probs = np.exp(next_logits)
        probs = probs / probs.sum()
        ids.append(int(rng.choice(len(probs), p=probs)))

    return "".join(ITOS[i] for i in ids)


class handler(BaseHTTPRequestHandler):
    def _send_json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send_json(200, {"status": "ok", "model": "mini-llm (onnx)"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
            data = json.loads(self.rfile.read(length) or b"{}")
            text = generate_text(
                prompt=str(data.get("prompt", "ROMEO:")),
                temperature=float(data.get("temperature", 0.8)),
                max_chars=int(data.get("max_chars", 500)),
            )
            self._send_json(200, {"text": text})
        except ValueError as e:
            self._send_json(400, {"error": str(e)})
        except Exception as e:  # keep the client answer JSON-shaped
            self._send_json(500, {"error": f"Generation failed: {e}"})

    def log_message(self, *args):  # quieter logs
        pass
