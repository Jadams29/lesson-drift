#!/bin/bash
# scripts/wsl/train_w.sh — trains W (PLAN.md §4 "W"): QLoRA on bf16 Qwen3-4B-Instruct-2507 @ cdbee75 (4-bit), rank 16,
# all projections, 2 epochs, loss on assistant turns only. Resumable from ~/adapters/w-seed1/ckpt.
# Stop vLLM first (12 GB GPU).
# Usage: bash train_w.sh   Reads /mnt/c/Development/lesson-drift/results/w_data/train.jsonl; writes ~/adapters/w-seed1.
set -euo pipefail
source "$HOME/.local/bin/env"
cd "$HOME/envs/unsloth-train"
export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=120
uv run python - <<'PY'
import json, math, os, random, re, time
import torch
from unsloth import FastLanguageModel

DATA = "/mnt/c/Development/lesson-drift/results/w_data/train.jsonl"
OUT = os.path.expanduser("~/adapters/w-seed1")
CKPT = os.path.join(OUT, "ckpt")
MAX_LEN, EPOCHS, ACCUM, LR, WARMUP, SAVE_EVERY, SEED = 8192, 2, 16, 1e-4, 30, 100, 3407
ASSISTANT = re.compile(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", re.S)

torch.manual_seed(SEED)
# Official Qwen/Qwen3-4B-Instruct-2507 @ cdbee75, pre-quantized to 4-bit by scripts/wsl/quantize_4b.sh
model, tok = FastLanguageModel.from_pretrained(
    os.path.expanduser("~/models/qwen3-4b-2507-bnb4"), max_seq_length=MAX_LEN, load_in_4bit=True,
    use_exact_model_name=True,  # else Unsloth swaps in its own unsloth/ repo
)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=16, use_gradient_checkpointing="unsloth", random_state=SEED,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)


def encode(row):
    """Token ids and labels: only assistant-turn tokens (content, tool calls and <|im_end|>) are learned."""
    text = tok.apply_chat_template(row["messages"], tools=row["tools"], tokenize=False)
    enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=MAX_LEN)
    spans = [m.span(1) for m in ASSISTANT.finditer(text)]
    labels = [t if any(a <= s < b for a, b in spans) else -100 for t, (s, _) in zip(enc["input_ids"], enc["offset_mapping"])]
    return enc["input_ids"], labels


rows = [json.loads(l) for l in open(DATA)]
data = [encode(r) for r in rows]
learned = sum(sum(l != -100 for l in labels) for _, labels in data)
print(f"{len(data)} examples, {sum(len(i) for i, _ in data):,} tokens, {learned:,} learned", flush=True)
ids0, labels0 = data[0]
print("learned text of example 0:", repr(tok.decode([t for t in labels0 if t != -100])[:300]), flush=True)

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
total = math.ceil(len(data) / ACCUM) * EPOCHS
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / WARMUP) * max(0.0, (total - s) / max(1, total - WARMUP)))
step = 0
if os.path.exists(os.path.join(CKPT, "state.pt")):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(os.path.join(CKPT, "adapter_model.safetensors")))
    state = torch.load(os.path.join(CKPT, "state.pt"))
    opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"]); step = state["step"]
    print(f"resumed at update {step}/{total}", flush=True)

model.train()
started, running = time.time(), []
per_epoch = math.ceil(len(data) / ACCUM)
for epoch in range(EPOCHS):
    order = list(range(len(data)))
    random.Random(SEED + epoch).shuffle(order)
    for u in range(per_epoch):
        if epoch * per_epoch + u < step:
            continue  # done before a resume
        for i in order[u * ACCUM:(u + 1) * ACCUM]:
            ids, labels = data[i]
            ids_t = torch.tensor([ids], device="cuda")
            loss = model(input_ids=ids_t, labels=torch.tensor([labels], device="cuda")).loss / ACCUM
            loss.backward()
            running.append(float(loss) * ACCUM)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        step += 1
        if step % 20 == 0:
            el = time.time() - started
            print(f"update {step}/{total} epoch {epoch + 1} loss {sum(running) / len(running):.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} elapsed {el / 60:.0f} min", flush=True)
            running = []
        if step % SAVE_EVERY == 0 or step == total:
            model.save_pretrained(CKPT)
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, os.path.join(CKPT, "state.pt"))
model.save_pretrained(OUT)
print(f"done: adapter saved to {OUT} ({sorted(os.listdir(OUT))}); peak GPU GiB "
      f"{torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)
PY
