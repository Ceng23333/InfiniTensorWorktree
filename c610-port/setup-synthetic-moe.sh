#!/bin/bash
# Synthetic sharded-MoE index for the serve-surface gate's negative path.
# Mechanics-only: the gate reads model.safetensors.index.json (CPU-only,
# never tensors). Real-recorded 30B classification (18480 keys) lives in
# the freeze LOCK; C610 has no MoE sharded checkpoint, so this synthetic
# 2-layer qwen3_moe index exercises classify -> ledger -> raise locally.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
D=$FX/synthetic-moe-idx
rm -rf "$D"; mkdir -p "$D"

cat > "$D/config.json" <<'EOF'
{
  "model_type": "qwen3_moe",
  "architectures": ["Qwen3MoeForCausalLM"],
  "num_hidden_layers": 2,
  "hidden_size": 1024,
  "tie_word_embeddings": false,
  "num_experts": 8,
  "num_experts_per_tok": 2
}
EOF

python3 - <<'PYEOF'
import json
wm = {}
files = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
def add(k, i=0):
    wm[k] = files[i % 2]
add("model.embed_tokens.weight")
add("lm_head.weight")
add("model.norm.weight")
NL = 2
for i in range(NL):
    p = f"model.layers.{i}."
    for s in ("self_attn.q_proj.weight", "self_attn.k_proj.weight",
              "self_attn.v_proj.weight", "self_attn.o_proj.weight",
              "self_attn.q_norm.weight", "self_attn.k_norm.weight",
              "input_layernorm.weight", "post_attention_layernorm.weight",
              "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
        add(p + s)
    add(p + "mlp.gate.weight")           # -> moe.router/softmax_topk_route
    for e in range(8):
        for s in ("gate_proj", "up_proj", "down_proj"):
            add(f"{p}mlp.experts.{e}.{s}.weight")   # -> moe.experts/grouped_gemm
json.dump({"weight_map": wm, "metadata": {"total_size": len(wm) * 4}},
          open("/home/admin01/workspace_c610/shim-freeze-20261214/synthetic-moe-idx/model.safetensors.index.json", "w"),
          indent=1)
print(f"synthetic index: {len(wm)} keys")
PYEOF
ls "$D"
echo SYNTHETIC_MOE_INDEX_DONE
