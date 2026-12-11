"""CAMPAIGN — three-arm comparison: native torch+HF vs native InfiniLM vs
infinitorch shim (HF entry + infinicore).

Same prompt, greedy (top_k=1), same max_new_tokens; per-arm decode timing and
outputs → three-way parity matrix + ms/tok table. Usage:
    campaign_three_arm.py <model_dir> <layers> <new_tokens> <out.json>
"""
import json
import os
import statistics
import sys
import time

MODEL_DIR = sys.argv[1]
LAYERS = int(sys.argv[2])
NEW = int(sys.argv[3])
OUT = sys.argv[4] if len(sys.argv) > 4 else "artifacts/campaign.json"
PROMPT = os.environ.get("CAMPAIGN_PROMPT", "The capital of France is")
IDX = 0

results = {"model": MODEL_DIR, "layers": LAYERS, "new_tokens": NEW, "prompt": PROMPT, "arms": {}}

# ============================ Arm A: native torch + HF ============================
import torch as real_torch
import torch as _torch
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
pids = tok(PROMPT, return_tensors="pt").input_ids.cuda(IDX)
T = int(pids.shape[1])
cfg = AutoConfig.from_pretrained(MODEL_DIR)
cfgd = json.load(open(os.path.join(MODEL_DIR, "config.json")))
cfg.num_hidden_layers = LAYERS
cfg._attn_implementation = "eager"
hf = AutoModelForCausalLM.from_pretrained(MODEL_DIR, config=cfg,
                                          torch_dtype=real_torch.bfloat16).cuda(IDX).eval()
ids = pids
past = None
with real_torch.no_grad():
    out = hf(input_ids=ids, use_cache=True)
    past = out.past_key_values
    nxt = int(out.logits[:, -1, :].argmax(-1))
    ms = []
    toks_a = []
    for _ in range(NEW - 1):
        t = time.perf_counter()
        out = hf(input_ids=_torch.tensor([[nxt]]).cuda(IDX), past_key_values=past, use_cache=True)
        real_torch.cuda.synchronize(IDX)
        ms.append((time.perf_counter() - t) * 1e3)
        nxt = int(out.logits[:, -1, :].argmax(-1))
        past = out.past_key_values
        toks_a.append(nxt)
del hf
results["arms"]["A_native_torch_hf"] = {
    "ms_tok": round(statistics.mean(ms[-max(1, NEW // 2):]), 1),
    "prefill_argmax": toks_a and None,
    "tokens_after_prefill": toks_a,
    "text": tok.decode(toks_a),
}
print(f"[camp] A done: {results['arms']['A_native_torch_hf']['ms_tok']} ms/tok")

# ============================ Arm C: shim (HF entry + infinicore) ============================
import infinitorch as it
from infinitorch import from_torch
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim
from infinitorch.services.foreign_stream import foreign_stream_attach

_modules.set_param_dtype(real_torch.bfloat16)
scfg = shim.Qwen3Config(hidden_size=cfgd["hidden_size"], intermediate_size=cfgd["intermediate_size"],
                        num_hidden_layers=LAYERS, num_attention_heads=cfgd["num_attention_heads"],
                        num_key_value_heads=cfgd["num_key_value_heads"], head_dim=cfgd["head_dim"],
                        vocab_size=cfgd["vocab_size"], max_position_embeddings=cfgd["max_position_embeddings"],
                        rms_norm_eps=cfgd["rms_norm_eps"], rope_theta=cfgd["rope_theta"],
                        tie_word_embeddings=False, attn_implementation="eager")
model = shim.Qwen3ForCausalLM(scfg)
paths = {}
for path, mod in model.named_modules():
    if path:
        paths[path] = mod
from safetensors import safe_open
idxp = os.path.join(MODEL_DIR, "model.safetensors.index.json")
if os.path.exists(idxp):
    shards = sorted(set(json.load(open(idxp))["weight_map"].values()))
else:
    shards = ["model.safetensors"]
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
foreign_stream_attach()
t_c = time.perf_counter()
gen = model.generate(from_torch(pids), max_new_tokens=NEW, cache="static")
real_torch.cuda.synchronize(IDX)
dt_c = time.perf_counter() - t_c
toks_c = gen[0].tolist()[T:]          # generated tail
results["arms"]["C_shim_hf_infinicore"] = {
    "ms_tok_total_incl_prefill": round(dt_c / (T + len(toks_c) - 1) * 1e3, 1), "tokens_after_prefill": toks_c[1:],
    "text": tok.decode(toks_c[1:]),
}
print(f"[camp] C done: {len(toks_c[1:])} tokens")

# ============================ Arm B: native InfiniLM ============================
try:
    from infinilm.llm import LLM
    from infinilm.llm.sampling_params import SamplingParams
    lm = LLM(model_path=MODEL_DIR, device=os.environ.get("INFINILM_DEV", "mars"), tensor_parallel_size=1,
             pipeline_parallel_size=1, max_batch_size=1, max_tokens=NEW,
             temperature=1.0, top_k=1, top_p=1.0, enable_graph=False,
             cache_type="static", max_cache_len=T + NEW + 8, skip_load=False,
             weight_load_mode="async")
    sp = SamplingParams(max_tokens=NEW)
    t = time.perf_counter()
    outs = lm.generate(prompts=[PROMPT], sampling_params=sp, use_tqdm=False)
    dt = time.perf_counter() - t
    lm.close()
    o = outs[0]
    ntok = len(o.outputs[0].token_ids)
    results["arms"]["B_native_infinilm"] = {
        "ms_tok_total_incl_prefill": round(dt / max(1, ntok) * 1e3, 1),
        "tokens": o.outputs[0].token_ids,
        "text": o.outputs[0].text,
    }
    print(f"[camp] B done: {ntok} tokens, {dt:.1f}s")
except Exception as e:
    results["arms"]["B_native_infinilm"] = {"error": f"{type(e).__name__}: {e}"}
    print(f"[camp] B failed: {e}")

# ============================ parity matrix ============================
ta = results["arms"]["A_native_torch_hf"]["tokens_after_prefill"]
tc = results["arms"]["C_shim_hf_infinicore"]["tokens_after_prefill"]
n = min(len(ta), len(tc))
results["parity"] = {
    "A_vs_C_matching_prefix": next((i for i in range(n) if ta[i] != tc[i]), n),
    "A_vs_C_match_count": sum(1 for i in range(n) if ta[i] == tc[i]),
    "of": n,
}
if "tokens" in results["arms"].get("B_native_infinilm", {}):
    tb = results["arms"]["B_native_infinilm"]["tokens"]
    nb = min(len(ta), len(tb))
    results["parity"]["A_vs_B_matching_prefix"] = next((i for i in range(nb) if ta[i] != tb[i]), nb)

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(results, fh, indent=1, default=str)
print(json.dumps(results["parity"], indent=1))
print(json.dumps({k: v.get("ms_tok", v.get("ms_tok_total_incl_prefill")) for k, v in results["arms"].items()}, indent=1))
