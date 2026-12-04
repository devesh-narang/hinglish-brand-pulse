"""Download the three encoders once and store them as safetensors in a local folder.

Why: two of the models (hing-roberta, MuRIL) only ship pytorch_model.bin on the
Hub. Recent transformers versions then try to fetch a converted safetensors
file in the background, which hung on this machine. Converting once locally
avoids that and makes loading faster.
"""
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer

MODELS = ["l3cube-pune/hing-roberta", "google/muril-base-cased", "FacebookAI/xlm-roberta-base"]
dest_root = Path(sys.argv[1] if len(sys.argv) > 1 else "D:/Dell/Dev/hf-models")

for name in MODELS:
    dest = dest_root / name.split("/")[-1]
    if (dest / "model.safetensors").exists():
        print("have", dest); continue
    src = Path(snapshot_download(name, allow_patterns=["*.json", "*.txt", "*.model", "pytorch_model.bin"]))
    state = torch.load(src / "pytorch_model.bin", map_location="cpu", weights_only=True)
    state = {k: v.contiguous().clone() for k, v in state.items()}  # untie shared tensors
    dest.mkdir(parents=True, exist_ok=True)
    save_file(state, str(dest / "model.safetensors"), metadata={"format": "pt"})
    AutoConfig.from_pretrained(src).save_pretrained(dest)
    AutoTokenizer.from_pretrained(src).save_pretrained(dest)
    print("saved", dest, len(state), "tensors")
