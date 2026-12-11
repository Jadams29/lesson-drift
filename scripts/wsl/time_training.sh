#!/bin/bash
# scripts/wsl/time_training.sh — times QLoRA training (PLAN.md §4 W settings: bf16 Qwen3-4B-Instruct-2507 in 4-bit,
# rank 16, all projections) on real agent trajectories, to project W's training time. Stop vLLM first (12 GB GPU).
# Usage: bash time_training.sh [steps]   Reads /mnt/c/Development/lesson-drift/results/timing/examples.jsonl.
set -euo pipefail
source "$HOME/.local/bin/env"
cd "$HOME/envs/unsloth-train"
STEPS="${1:-40}" uv run python - <<'PY'
import json, os, statistics, time
import torch
from unsloth import FastLanguageModel

MAX_LEN = 8192
model, tok = FastLanguageModel.from_pretrained(
    "Qwen/Qwen3-4B-Instruct-2507",
    revision="cdbee75f17c01a7cc42f958dc650907174af0554",
    max_seq_length=MAX_LEN,
    load_in_4bit=True,
    use_exact_model_name=True,  # else Unsloth swaps in its own unsloth/ repo and drops the pinned revision
)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=16, use_gradient_checkpointing="unsloth",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
rows = [json.loads(l) for l in open("/mnt/c/Development/lesson-drift/results/timing/examples.jsonl")]
texts = [tok.apply_chat_template(r["messages"], tools=r["tools"], tokenize=False) for r in rows]
lengths = [len(tok(t)["input_ids"]) for t in texts]
print(f"{len(rows)} examples; tokens per example: mean {statistics.mean(lengths):.0f}, "
      f"median {statistics.median(lengths):.0f}, max {max(lengths)}", flush=True)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
model.train()
steps, warmup = int(os.environ["STEPS"]), 5
tokens, started = 0, None
for i in range(steps + warmup):
    if i == warmup:
        torch.cuda.synchronize(); started = time.time(); tokens = 0
    batch = tok(texts[i % len(texts)], return_tensors="pt", truncation=True, max_length=MAX_LEN).to("cuda")
    loss = model(**batch, labels=batch["input_ids"]).loss
    loss.backward(); opt.step(); opt.zero_grad()
    tokens += batch["input_ids"].shape[1]
torch.cuda.synchronize()
secs = time.time() - started
rate = tokens / secs
per_example = secs / steps
mean_len = statistics.mean(lengths)
print(f"{steps} steps, {tokens} tokens in {secs:.1f} s -> {rate:,.0f} tokens/s, {per_example:.2f} s/example")
print(f"peak GPU GiB {torch.cuda.max_memory_allocated() / 2**30:.2f}")
for n in (1000, 3900, 10000):
    for epochs in (1, 2):
        print(f"projection: {n:>6} examples x {epochs} epoch(s) ~ {n * epochs * mean_len / rate / 3600:.1f} h")
PY
