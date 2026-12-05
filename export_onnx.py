"""Export the trained Mini LLM checkpoint to ONNX for the Vercel web app.

Reads (never modifies) the source project at ../mini-llm-from-scratch:
  checkpoint.pt  -- trained weights + config + character list
  model.py       -- the GPT definition, imported read-only

Writes into this folder:
  model.onnx       -- the same trained model in ONNX format
  model_meta.json  -- character list, config, block size for the web runtime

Run with this project's venv:
  .venv/bin/python export_onnx.py
"""

import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "mini-llm-from-scratch")
sys.path.insert(0, SRC)

from model import GPT, GPTConfig  # noqa: E402


class LogitsOnly(torch.nn.Module):
    """Wrap the GPT so the ONNX graph has a single output: logits."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, idx):
        logits, _ = self.model(idx)
        return logits


def main():
    ckpt = torch.load(
        os.path.join(SRC, "checkpoint.pt"), map_location="cpu", weights_only=False
    )
    config = GPTConfig(**ckpt["config"])
    model = GPT(config)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print("config:", ckpt["config"])
    print("params:", model.num_params())
    print("vocab:", len(ckpt["chars"]), "chars")

    wrapped = LogitsOnly(model)
    dummy = torch.randint(0, len(ckpt["chars"]), (1, 16), dtype=torch.long)
    out_path = os.path.join(HERE, "model.onnx")
    torch.onnx.export(
        wrapped,
        dummy,
        out_path,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "logits": {0: "batch", 1: "seq"},
        },
        opset_version=18,
    )
    print("wrote", out_path, os.path.getsize(out_path), "bytes")

    # The dynamo exporter stores weights in an external .data file.
    # Inline them so model.onnx is one self-contained file for Vercel.
    import onnx

    m = onnx.load(out_path)  # loads external weights into memory
    onnx.save_model(m, out_path)  # default save inlines all tensors
    data_file = out_path + ".data"
    if os.path.exists(data_file):
        os.remove(data_file)
    print("inlined weights:", out_path, os.path.getsize(out_path), "bytes")

    meta = {
        "chars": ckpt["chars"],
        "config": ckpt["config"],
        "block_size": ckpt["config"]["block_size"],
        "vocab_size": len(ckpt["chars"]),
    }
    with open(os.path.join(HERE, "model_meta.json"), "w") as f:
        json.dump(meta, f)
    print("wrote model_meta.json")


if __name__ == "__main__":
    main()
