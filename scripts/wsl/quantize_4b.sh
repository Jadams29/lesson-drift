#!/bin/bash
# scripts/wsl/quantize_4b.sh — one-time: loads the official bf16 Qwen/Qwen3-4B-Instruct-2507 @ cdbee75, quantizes it to
# bnb 4-bit (as Unsloth's load_in_4bit does) and saves it to ~/models/qwen3-4b-2507-bnb4, so W's training loads a small
# pre-quantized copy of the official weights (loading bf16 each time exhausted RAM on 2026-12-11). Stop vLLM first.
set -euo pipefail
source "$HOME/.local/bin/env"
cd "$HOME/envs/unsloth-train"
uv run python - <<'PY'
import os
from unsloth import FastLanguageModel

SRC, REV = "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"
OUT = os.path.expanduser("~/models/qwen3-4b-2507-bnb4")
model, tok = FastLanguageModel.from_pretrained(SRC, revision=REV, max_seq_length=8192, load_in_4bit=True,
                                               use_exact_model_name=True)
model.save_pretrained(OUT)
tok.save_pretrained(OUT)
with open(os.path.join(OUT, "PROVENANCE.txt"), "w") as f:
    f.write(f"{SRC} @ {REV} (official Qwen org), quantized to bnb 4-bit nf4 on load by Unsloth, saved unchanged.\n")
print("saved", OUT, sorted(os.listdir(OUT)))
PY
