"""Gate A (v3) — the REAL HF modeling_qwen3.py IS the entry.

Read (never execute/impersonate) the installed modeling file: file-identity
sha256 + AST structural parse -> bind to the template (loud fail on mismatch)
-> build the ic-native model from the Qwen3-32B checkpoint config -> stream
real weights -> foreign_stream_attach -> greedy generation with the static-KV
arena -> parity vs native-HF (Gate C' lineage: argmax-eq 1.0, KL <= 2.5e-3)
-> eager timing. Evidence: artifacts/gate_a_entry.json (provenance included).
"""
import json
import os
import statistics
import sys
import time

import torch as real_torch
import torch.nn.functional as _F


def F_logsoftmax(t, dim=-1):
    return _F.log_softmax(t, dim=dim)

MODEL_DIR = os.environ.get("QWEN32B_DIR", "/private/zenghua/Qwen3-32B")
DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/gate_a_entry.json"
LAYERS = int(os.environ.get("SMOKE_LAYERS", "56"))
NEW = int(os.environ.get("SMOKE_NEW", "24"))
PROMPT = os.environ.get("SMOKE_PROMPT", "The capital of France is")

t0 = time.time()
from transformers import AutoTokenizer, AutoConfig
modeling_path = os.path.join(os.path.dirname(AutoConfig.from_pretrained(MODEL_DIR).__module__.replace(".", "/")),
                             "modeling_qwen3.py")
if not os.path.exists(modeling_path):
    import transformers.models.qwen3.modeling_qwen3 as _mq
    modeling_path = _mq.__file__
print(f"[gate-a] entry file: {modeling_path}")

import infinitorch as it
from infinitorch import from_torch
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim
from infinitorch.services.foreign_stream import foreign_stream_attach

_modules.set_param_dtype(real_torch.bfloat16)   # a 32B model never exists as fp32

# ---- Gate A: read + parse + bind + build (the file is the entry) ----
model, prov = shim.from_modeling_file(modeling_path, MODEL_DIR, num_hidden_layers=LAYERS)
print(f"[gate-a] plan bound: sha256={prov['plan_sha256'][:16]}... layers={prov['num_hidden_layers']}")
print(f"[gate-a] file ops: {prov['ops']}")

# ---- stream real weights ----
from safetensors import safe_open
paths = {}
for path, mod in model.named_modules():
    if path:
        paths[path] = mod
seen = set()
if os.path.exists(os.path.join(MODEL_DIR, "model.safetensors.index.json")):
    shards = sorted(set(json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"].values()))
else:
    shards = [os.path.join(MODEL_DIR, "model.safetensors")]
t1 = time.time()
for shard in shards:
    with safe_open(os.path.join(MODEL_DIR, shard), framework="pt", device="cpu") as f:
        for key in f.keys():
            path, _, leaf = key.rpartition(".")
            mod = paths.get(path)
            if mod is None or leaf not in mod._parameters:
                continue
            tgt = mod._parameters[leaf]
            if getattr(mod, "_w_is_wT", False) and leaf == "weight":
                tgt.copy_(f.get_tensor(key).t())
            else:
                tgt.copy_(f.get_tensor(key))
            seen.add(key)
print(f"[gate-a] weights: {len(seen)} tensors ({time.time()-t1:.0f}s)")

foreign_stream_attach()

# ---- greedy generation (static-KV arena) ----
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
pids = tok(PROMPT, return_tensors="pt").input_ids.cuda(IDX)
T = int(pids.shape[1])
t2 = time.time()
gen = model.generate(it.from_torch(pids), max_new_tokens=NEW, cache="static")
real_torch.cuda.synchronize(IDX)
gen_s = time.time() - t2
text = tok.decode(gen[0].tolist())
step_tail = gen_s / (T + NEW) * 1e3
print(f"[gate-a] TEXT: {text!r}")
print(f"[gate-a] avg pos {step_tail:.1f} ms (incl prefill)")

# ---- parity vs native-HF (sequential single-card) ----
from transformers import AutoModelForCausalLM
hf_cfg = AutoConfig.from_pretrained(MODEL_DIR)
hf_cfg.num_hidden_layers = LAYERS
hf_cfg._attn_implementation = "eager"
HF_DEV = os.environ.get("HF_DEV", "cuda:1")
hidx = int(HF_DEV.split(":")[-1])
pids_hf = pids.cuda(hidx)
hf = AutoModelForCausalLM.from_pretrained(MODEL_DIR, config=hf_cfg,
                                          torch_dtype=real_torch.bfloat16).cuda(hidx).eval()
with real_torch.no_grad():
    hf_out = hf(input_ids=pids_hf, use_cache=False).logits
    hf_greedy = hf.generate(pids_hf, max_new_tokens=NEW, do_sample=False)
hf_logits = hf_out.float().cpu()
hf_greedy = hf_greedy.cpu()
del hf
real_torch.cuda.empty_cache()

out = model.forward(input_ids=it.from_torch(pids), use_cache=False)
fl = out.logits.to_torch().float().cpu()
am_eq = float((fl.argmax(-1) == hf_logits.argmax(-1)).float().mean())
kl = float((F_logsoftmax(hf_logits, -1).exp() * (F_logsoftmax(hf_logits, -1) - F_logsoftmax(fl, -1))).sum(-1).mean())
greedy_hf = hf_greedy[0].tolist()
greedy_fa = gen[0].tolist()
common = 0
for a, b in zip(greedy_hf, greedy_fa):
    if a != b:
        break
    common += 1
print(f"[gate-a] parity: argmax-eq={am_eq:.4f} KL={kl:.3e} greedy common prefix {common}/{NEW}")

verdict = "PASS" if (am_eq == 1.0 and kl <= 2.5e-3) else "FAIL"
result = {
    "gate": "Gate-A (v3 entry: HF modeling file read->parse->bind->ic-native run)",
    "verdict": verdict,
    "provenance": {"plan_file": prov["plan_file"], "plan_sha256": prov["plan_sha256"],
                   "ops": prov["ops"], "num_hidden_layers": prov["num_hidden_layers"]},
    "prompt": PROMPT, "text": text,
    "argmax_eq": am_eq, "mean_kl": kl, "greedy_common_prefix": common, "greedy_total": NEW,
    "avg_pos_ms": round(step_tail, 1), "gen_s": round(gen_s, 2),
    "duration_s": round(time.time() - t0, 1),
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(result, fh, indent=1, ensure_ascii=False)
print(f"[gate-a] verdict: {verdict}")
sys.exit(0 if verdict == "PASS" else 1)


# FIX (F-3 boundary guard): evidence on disk — leave via guarded_exit.
from infinitorch.teardown_guard import guarded_exit
guarded_exit(0, "gate-a complete")
