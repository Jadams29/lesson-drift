#!/bin/bash
# scripts/wsl/download_8b.sh — fetch Qwen/Qwen3-8B-AWQ (official Qwen org) for the 8B lesson-following test; print its commit
set -euo pipefail
source "$HOME/.local/bin/env"
cd "$HOME/envs/vllm-serve"
uv run hf download Qwen/Qwen3-8B-AWQ --quiet >/dev/null
ls "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-8B-AWQ/snapshots/"
uv run vllm serve --help=all 2>/dev/null | grep -o -- "--default-chat-template-kwargs" | head -1 || true
