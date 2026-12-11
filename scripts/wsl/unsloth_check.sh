#!/bin/bash
# scripts/wsl/unsloth_check.sh — Day-1 check: Unsloth env + 1-step QLoRA on Qwen3-4B-Instruct-2507;
# saves a dummy adapter to ~/adapters/p0-dummy so gate P0 can test LoRA serving in vLLM. Stop vLLM first (12 GB GPU).
set -euo pipefail
source "$HOME/.local/bin/env"
mkdir -p "$HOME/envs" "$HOME/adapters"
cd "$HOME/envs"
[ -d unsloth-train ] || uv init --bare --python 3.12 unsloth-train
cd unsloth-train
uv add unsloth 2>&1 | tail -5
uv run python - <<'PY'
import os
import torch
from unsloth import FastLanguageModel

model, tok = FastLanguageModel.from_pretrained(
    "Qwen/Qwen3-4B-Instruct-2507",
    revision="cdbee75f17c01a7cc42f958dc650907174af0554",
    max_seq_length=2048,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
msgs = [{"role": "user", "content": "Weight of part P-0042?"},
        {"role": "assistant", "content": "I will call get_part with part_id P-0042."}]
batch = tok(tok.apply_chat_template(msgs, tokenize=False), return_tensors="pt").to("cuda")
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
model.train()
loss = model(**batch, labels=batch["input_ids"]).loss
loss.backward()
opt.step()
print("loss", round(float(loss), 4), "| peak GPU GiB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
out = os.path.expanduser("~/adapters/p0-dummy")
model.save_pretrained(out)
print("adapter saved:", sorted(os.listdir(out)))
PY
