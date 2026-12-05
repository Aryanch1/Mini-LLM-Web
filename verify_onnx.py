"""Verify the ONNX export against the original PyTorch model.

Compares next-character logits (last position and all positions) for a few
sequence lengths, to confirm the dynamic sequence axis works and the numbers
match the trained model.
"""

import os
import sys

import numpy as np
import onnxruntime as ort
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "mini-llm-from-scratch")
sys.path.insert(0, SRC)

from model import GPT, GPTConfig  # noqa: E402


def main():
    ckpt = torch.load(
        os.path.join(SRC, "checkpoint.pt"), map_location="cpu", weights_only=False
    )
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    sess = ort.InferenceSession(
        os.path.join(HERE, "model.onnx"), providers=["CPUExecutionProvider"]
    )

    stoi = {ch: i for i, ch in enumerate(ckpt["chars"])}
    worst = 0.0
    for text in ["ROMEO:", "To be, or not to be, that is the question:", "JULIET:\nO Romeo, Romeo!"]:
        ids = [stoi[c] for c in text]
        x = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            pt_logits, _ = model(x)
        pt = pt_logits.numpy()
        ox = sess.run(["logits"], {"input_ids": np.array([ids], dtype=np.int64)})[0]
        diff = float(np.max(np.abs(pt - ox)))
        worst = max(worst, diff)
        print(f"T={len(ids):3d}  shape pt={pt.shape} onnx={ox.shape}  max|diff|={diff:.3e}")
    print(f"WORST max abs diff across all positions: {worst:.3e}")


if __name__ == "__main__":
    main()
