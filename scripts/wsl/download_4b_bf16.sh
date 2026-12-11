#!/bin/bash
# scripts/wsl/download_4b_bf16.sh — downloads the bf16 base W is trained from (PLAN.md §4), official Qwen org only,
# at the pinned revision. Resumable: re-run after a network error.
set -euo pipefail
source "$HOME/.local/bin/env"
cd "$HOME/envs/unsloth-train"
export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=120
for attempt in 1 2 3 4 5; do
  uv run hf download Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 && exit 0
  echo "attempt $attempt failed; retrying in 30 s"; sleep 30
done
exit 1
