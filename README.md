# Mini LLM — Web Edition (Vercel)

A tiny language model, trained from scratch on the complete works of
Shakespeare, running live on the web.

**This is the exact same trained model** as the
[Mini LLM From Scratch](../mini-llm-from-scratch) project — the same
9,964,480-parameter GPT-style transformer, the same weights, the same
81-character vocabulary. The only difference is the packaging: the PyTorch
checkpoint was exported to **ONNX** format, so the model runs with the small
onnxruntime + numpy stack instead of PyTorch. That keeps the whole
deployment at roughly **184 MB**, which fits inside Vercel's 250 MB
serverless limit. PyTorch alone is about 800 MB and would not fit.

The export was verified numerically: on identical inputs, the ONNX model's
logits match the original PyTorch model's logits to within **9 × 10⁻⁶**
(ordinary float32 rounding noise), at several different sequence lengths.

## What it does

Type a starting line — the page begins with `ROMEO:` — pick a temperature
and a length, and press **Generate**. The model continues your text one
character at a time, in the style it learned from Shakespeare's plays and
poems, using the same sampling settings as the original generator
(temperature scaling, top-k 40).

## Honest limits

- This is a **small** model — about 10 million parameters, where modern
  chat models have hundreds of billions. It learned the *shape* of
  Shakespeare's writing, not meaning.
- It writes in old play style, mixes real words with invented ones, and
  cannot answer questions or hold a conversation. It only continues text.
- It only knows the 81 characters in its training text. Characters outside
  that set in your prompt are dropped.
- Generation is one forward pass per character on a serverless CPU, so a
  long output takes a while. Requests are capped at 600 new characters.

## Deploy to Vercel

No settings are needed:

1. Import this repository into Vercel (or run `vercel` in this folder).
2. That is all. The static page is `index.html`, the function is
   `api/generate.py`, and `vercel.json` already tells Vercel to bundle
   `model.onnx` and `model_meta.json` with the function and allows it
   up to 60 seconds per request.

## How it works

| File | What it is |
| --- | --- |
| `index.html` | The page: prompt box, temperature slider (0.2–1.2), length choice, output panel |
| `api/generate.py` | Vercel Python function. Loads `model.onnx` once with onnxruntime, then samples one character at a time in pure numpy (temperature + top-k 40). No torch import. |
| `model.onnx` | The trained model in ONNX format (single self-contained file, ~40 MB), dynamic sequence length |
| `model_meta.json` | The 81 characters, the model config, and the block size (256) |
| `requirements.txt` | Only `onnxruntime` and `numpy`, pinned to the tested versions |
| `export_onnx.py` | Rebuilds `model.onnx` + `model_meta.json` from the source checkpoint |
| `verify_onnx.py` | Compares ONNX vs PyTorch logits to prove the export is faithful |
| `test_local.py` | End-to-end local test: direct generation plus a real HTTP POST through the handler |

API:

| Route | What it does |
| --- | --- |
| `POST /api/generate` | JSON in: `{prompt, temperature, max_chars}` (max_chars capped at 600) — JSON out: `{text}` |
| `GET /api/generate` | Health check: `{"status": "ok"}` |

## Run it locally

```bash
python -m venv .venv
.venv/bin/pip install onnxruntime numpy
.venv/bin/python test_local.py   # generates real text through the handler
```

To serve the page locally you can use any static + function runner
(for example `vercel dev`).

## License

MIT License — Copyright (c) 2026 Aryanmouli Cherupalli. See `LICENSE`.
