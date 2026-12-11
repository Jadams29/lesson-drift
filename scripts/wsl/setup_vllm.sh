#!/bin/bash
# scripts/wsl/setup_vllm.sh — create the vLLM serving env in WSL (~/envs/vllm-serve) and verify GPU access
set -euo pipefail
source "$HOME/.local/bin/env"
mkdir -p "$HOME/envs"
cd "$HOME/envs"
[ -d vllm-serve ] || uv init --bare --python 3.12 vllm-serve
cd vllm-serve
uv add vllm 2>&1 | tail -15
uv run python - <<'PY'
import torch, vllm
print("vllm", vllm.__version__, "| torch", torch.__version__,
      "| cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
PY
