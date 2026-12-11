#!/bin/bash
# scripts/wsl/serve_8b.sh — serve Qwen3-8B-AWQ (official Qwen org) as study-model, thinking mode off, for the 8B lesson-following test
set -euo pipefail
export GPU_UTIL="${GPU_UTIL:-0.92}"   # 0.85 left 1.12 GiB KV < 1.12 GiB needed for 8192 tokens (2026-12-10)
MODEL="Qwen/Qwen3-8B-AWQ" exec bash "$(dirname "$0")/serve_vllm.sh" 4da05a8edb55c6046cce958586c33b61da07bb79 \
  --default-chat-template-kwargs '{"enable_thinking": false}'
