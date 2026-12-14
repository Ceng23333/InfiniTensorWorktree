"""CPU-only reproduction of the Qwen3-30B (MoE) serve exception on the shim
seam: classify every checkpoint key in model.safetensors.index.json against
the dense ruleset model's parameter paths. No cards, no server — the same
mapping the loaders (load_tp_weights / load_model_weights) apply, run on the
index file alone. SAFE DURING MEASURED PHASES."""
import json
import re

CKPT = "/private/zenghua/Qwen3-30B-A3B-Instruct-2507"
idx = json.load(open(f"{CKPT}/model.safetensors.index.json"))
cfg = json.load(open(f"{CKPT}/config.json"))
NL = cfg["num_hidden_layers"]
NE = cfg["num_experts"]

# dense ruleset parameter paths (the weights the shim model actually has)
def dense_paths():
    yield "model.embed_tokens.weight"
    qkv_bias = bool(cfg.get("qkv_bias", False))
    for i in range(NL):
        p = f"model.layers.{i}."
        for attn in ("self_attn.q_proj.weight", "self_attn.k_proj.weight",
                     "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                     "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                     "input_layernorm.weight",
                     "post_attention_layernorm.weight",
                     "mlp.gate_proj.weight", "mlp.up_proj.weight",
                     "mlp.down_proj.weight"):
            yield p + attn
        if qkv_bias:
            for b in ("self_attn.q_proj.bias", "self_attn.k_proj.bias",
                      "self_attn.v_proj.bias"):
                yield p + b
    yield "model.norm.weight"
    if not cfg.get("tie_word_embeddings", False):
        yield "lm_head.weight"

mapped = set(dense_paths())
keys = list(idx["weight_map"].keys())
unmapped = [k for k in keys if k not in mapped]
missing = [k for k in sorted(mapped) if k not in set(keys)]

def first_by_class(unmapped):
    classes = {}
    for k in unmapped:
        m = re.match(r"model\.layers\.(\d+)\.(.*)", k)
        cls = re.sub(r"\.\d+\.", ".N.", m.group(2)) if m else k
        classes.setdefault(cls, 0)
        classes[cls] += 1
    return classes

print("checkpoint keys total:", len(keys))
print("config: model_type=%s layers=%d experts=%d" %
      (cfg["model_type"], NL, NE))
print("dense ruleset parameters:", len(mapped))
print("UNMAPPED (would raise):", len(unmapped))
for cls, n in sorted(first_by_class(unmapped).items()):
    print(f"  {cls}: {n}")
print("missing from checkpoint (would raise after remap):", len(missing),
      sorted(missing)[:4])
print("first unmapped keys (the loader's raise shows sorted[:8]):")
for k in sorted(unmapped)[:8]:
    print(" ", k)
