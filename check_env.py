"""Check that the ARCTIC environment works (about 1 min). In the activated env:

  python check_env.py

Checks imports and versions, the GPU and flash-attention, both tokenizers, and a forward +
backward pass of a tiny ARCTIC model with flash-attention and with PyTorch SDPA.
"""

import importlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TESTED = {"torch": "2.7.1", "transformers": "4.51.3", "flash_attn": "2.7.4", "peft": "0.18.1"}
REQUIRED = ["torch", "transformers", "peft", "accelerate", "datasets", "tokenizers", "optimi",
            "numpy", "scipy", "pandas", "sklearn", "Bio", "nltk", "yaml", "tqdm", "arctic"]
OPTIONAL = ["flash_attn", "wandb"]
failed = []


def report(ok, name, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name:32s} {detail}")
    if not ok:
        failed.append(name)


# 1. Python and packages
print("Packages")
report(sys.version_info >= (3, 10), "python", sys.version.split()[0])
for name in REQUIRED + OPTIONAL:
    try:
        version = getattr(importlib.import_module(name), "__version__", "")
        note = f"(tested with {TESTED[name]})" if name in TESTED and not version.startswith(TESTED[name]) else ""
        report(True, name, f"{version} {note}")
    except Exception as e:
        if name in REQUIRED:
            report(False, name, f"{type(e).__name__}: {e}")
        else:
            print(f"  [--] {name:32s} not installed (optional)")

import torch
from transformers.utils import is_flash_attn_2_available

# 2. GPU
print("GPU")
gpu = torch.cuda.is_available()
blackwell = False
if gpu:
    cap = torch.cuda.get_device_capability(0)
    blackwell = cap[0] >= 10
    report(True, "cuda", f"{torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}), torch CUDA {torch.version.cuda}")
    report(torch.cuda.is_bf16_supported(), "bf16")
else:
    print(f"  [--] {'cuda':32s} no GPU found: CPU only (inference only, slow)")
flash = gpu and is_flash_attn_2_available()
if gpu:
    report(flash, "flash-attention 2", "available" if flash else "not available (models fall back to SDPA)")

# 3. Tokenizers
print("Tokenizers")
from transformers import PreTrainedTokenizerFast
from arctic.utils import convert_to_codons

for name, size in [("codon_tokenizer", 69), ("codon_tokenizer_sss", 70)]:
    tok = PreTrainedTokenizerFast.from_pretrained(ROOT / "tokenizer" / name)
    ids = tok(convert_to_codons("ATGGCCSSSTAA"))["input_ids"]
    sss_ok = (69 in ids) if size == 70 else ("SSS" not in tok.get_vocab())
    report(tok.vocab_size == size and sss_ok, name, f"vocab {tok.vocab_size}, ids {ids}")

# 4. Tiny ARCTIC model: forward + backward, flash-attention vs SDPA (same weights)
print("Model")
from arctic import ModernBertConfig, ModernBertForMaskedLM

device = "cuda" if gpu else "cpu"
torch.manual_seed(0)
input_ids = torch.randint(5, 69, (4, 64), device=device)
attention_mask = torch.ones_like(input_ids)
attention_mask[1, 40:] = 0  # padding, to exercise unpadding
attention_mask[3, 10:] = 0
labels = input_ids.masked_fill(attention_mask == 0, -100)

logits, state = {}, None
for impl in (["flash_attention_2"] if flash else []) + ["sdpa"]:
    config = ModernBertConfig(vocab_size=70, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                              intermediate_size=128, max_position_embeddings=64, pad_token_id=0,
                              attn_implementation=impl)
    model = ModernBertForMaskedLM(config).to(device)
    if state is None:
        state = model.state_dict()
    model.load_state_dict(state)
    try:
        with torch.autocast(device, dtype=torch.bfloat16, enabled=gpu):
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        out.loss.backward()
        grads_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
        logits[impl] = out.logits.float().detach()
        report(torch.isfinite(out.loss).item() and grads_ok, f"forward+backward {impl}", f"loss {out.loss.item():.4f}")
    except Exception as e:
        report(False, f"forward+backward {impl}", f"{type(e).__name__}: {str(e)[:80]}")

if len(logits) == 2:
    keep = attention_mask.bool()
    diff = (logits["flash_attention_2"][keep] - logits["sdpa"][keep]).abs().max().item()
    report(diff < 0.05, "flash-attn vs SDPA", f"max |diff| {diff:.4f} (bf16)")

print()
if failed:
    if blackwell and any(f.startswith("forward") for f in failed) and not shutil.which("ptxas-blackwell"):
        print("Blackwell GPU: run  ln -s $CONDA_PREFIX/bin/ptxas $CONDA_PREFIX/bin/ptxas-blackwell  (see README)")
    sys.exit(f"FAILED: {', '.join(failed)}")
print("All checks passed." + ("" if flash else " (flash-attention not used)"))
