"""Convert downloaded encoder checkpoints to local safetensors folders.

Why this exists: hing-roberta and MuRIL only ship ``pytorch_model.bin`` on the
Hub. Recent transformers versions then try to fetch a converted safetensors
file in the background, which hung on the build machine. Downloading the raw
files once (curl) and converting them here avoids that and loads faster.

Usage:
    python scripts/fetch_models.py <raw_dir> <out_dir>
raw_dir holds one sub-folder per model with config/tokenizer files and
pytorch_model.bin or model.safetensors (see README, "Training on CPU").
On Colab/Kaggle you do not need this: load the Hub names directly.
"""

import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

raw_root = Path(sys.argv[1] if len(sys.argv) > 1 else "D:/Dell/Dev/hf-raw")
out_root = Path(sys.argv[2] if len(sys.argv) > 2 else "D:/Dell/Dev/hf-models")

for src in sorted(p for p in raw_root.iterdir() if p.is_dir()):
    dest = out_root / src.name
    if (dest / "model.safetensors").exists():
        print("have", dest)
        continue
    if (src / "pytorch_model.bin").exists():
        state = torch.load(src / "pytorch_model.bin", map_location="cpu", weights_only=True)
    elif (src / "model.safetensors").exists():
        state = load_file(str(src / "model.safetensors"))
    else:
        print("skip (no weights yet)", src)
        continue
    state = {k: v.contiguous().clone() for k, v in state.items()}  # untie shared tensors
    dest.mkdir(parents=True, exist_ok=True)
    save_file(state, str(dest / "model.safetensors"), metadata={"format": "pt"})
    AutoConfig.from_pretrained(src).save_pretrained(dest)
    AutoTokenizer.from_pretrained(src).save_pretrained(dest)
    print("saved", dest, len(state), "tensors")
