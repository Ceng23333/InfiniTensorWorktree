"""M3P.1 proofs (torch-free): the minicpm5_moe registration on the
upstream adapter plan. Runs on CPU in the dl image."""
import json, os, sys, tempfile
sys.path.insert(0, os.environ.get("M3P1_ITROOT", "/fx/m16-rt/InfiniTorch"))
sys.path.insert(0, "/uni/InfiniLM/python")  # infinicore (unified tree)
from infinitorch.hf.registry import resolve
from infinitorch.loader_plan import classify_keys
from infinitorch.ni import ShimNotImplemented

ok = 0
REAL = "/models/minicpm5.16a3.v0314-st"

b = resolve(REAL)
assert b.kind == "minicpm5_moe", b.kind
assert b.vendored_model == "vllm_minicpm5_model_v3", b.vendored_model
assert b.eos_ids and b.max_ctx, (b.eos_ids, b.max_ctx)
print("P1 OK: resolve(minicpm5) kind=%s vendored=%s eos=%s ctx=%s" %
      (b.kind, b.vendored_model, b.eos_ids, b.max_ctx)); ok += 1

wm = json.load(open(REAL + "/model.safetensors.index.json"))["weight_map"]
mapped, unmapped = classify_keys(list(wm.keys()), b.loader_rules)
assert not unmapped, ("unmapped classes", {k: len(v) for k, v in unmapped.items()})
print("P2 OK: %d keys, all mapped (mapped families=%d)" %
      (len(wm), len(mapped))); ok += 1

tmp = tempfile.mkdtemp()
json.dump({"model_type": "stub_unknown_llama", "hidden_size": 512,
           "num_attention_heads": 8, "num_key_value_heads": 4,
           "head_dim": 64, "intermediate_size": 1024,
           "num_hidden_layers": 2, "vocab_size": 1000,
           "architectures": ["StubForCausalLM"]},
          open(tmp + "/config.json", "w"))
try:
    resolve(tmp)
    raise AssertionError("stub declined nothing")
except ShimNotImplemented as e:
    plan = getattr(e, "adapter_plan", None)
    assert plan is not None and plan.get("checkpoint"), plan
    print("P3 OK: stub decline carries adapter_plan (keys=%s)" %
          ((plan.get("checkpoint") or {}).get("keys"))); ok += 1

tmp2 = tempfile.mkdtemp()
json.dump({"model_type": "qwen3", "hidden_size": 512,
           "num_attention_heads": 8, "num_key_value_heads": 4,
           "head_dim": 64, "intermediate_size": 1024,
           "num_hidden_layers": 2, "vocab_size": 1000},
          open(tmp2 + "/config.json", "w"))
b4 = resolve(tmp2)
assert b4.kind == "qwen3", b4.kind
print("P4 OK: dense identity preserved (kind=qwen3)"); ok += 1

print("M3P1_PROOFS %d/4" % ok)
assert ok == 4
