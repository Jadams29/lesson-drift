#!/bin/bash
# scripts/wsl/serve_vllm.sh — serve the study model with vLLM on localhost:8000 (PLAN.md §8 flags)
# Usage: bash serve_vllm.sh [revision] [extra vllm args...]   e.g. "" --lora-modules p0=/home/josh/adapters/p0-dummy
# Model changed 2026-12-10: RedHatAI/Qwen3.5-9B-quantized.w4a16 left no KV-cache room on 12 GB
# (10.4 GiB weights; linear-attn/embeddings/vision unquantized) -> PLAN fallback Qwen3-4B-Instruct-2507 (official FP8).
# Prerequisites (root, once): apt-get install -y build-essential python3.12-dev   (Triton JIT needs gcc + Python.h)
set -euo pipefail
source "$HOME/.local/bin/env"
cd "$HOME/envs/vllm-serve"
MODEL="${MODEL:-Qwen/Qwen3-4B-Instruct-2507-FP8}"   # override with MODEL=... (pass its revision as $1)
REVISION="${1:-8591804019c8b22094c3b5b4454e0edc05dffc98}"
shift || true   # any further args (e.g. --lora-modules name=path) are passed to vllm serve
exec uv run vllm serve "$MODEL" \
  --revision "$REVISION" \
  --served-model-name study-model \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization "${GPU_UTIL:-0.85}" \
  --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --enable-lora --max-lora-rank 16 \
  "$@"
