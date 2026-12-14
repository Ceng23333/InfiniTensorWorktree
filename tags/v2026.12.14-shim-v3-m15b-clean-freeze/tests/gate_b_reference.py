"""Gate B reference (v2): adds per-submodule captures for HF fp32 and bf16 models."""
import sys
import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config as HFConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

TINY = dict(hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=8,
            num_key_value_heads=2, head_dim=32, vocab_size=1024, max_position_embeddings=512,
            rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=False)
WATCH = ["model.embed_tokens", "model.layers.0.input_layernorm", "model.layers.0.self_attn.q_proj",
         "model.layers.0.self_attn.q_norm", "model.layers.0.self_attn", "model.layers.0.mlp.gate_proj",
         "model.layers.0.mlp", "model.layers.0.post_attention_layernorm", "model.layers.0", "model.layers.1",
         "model.norm", "lm_head"]


def capture(model, ids):
    mods = dict(model.named_modules())
    store = {}
    hooks = []
    for name in WATCH:
        if name not in mods:
            continue

        def hook(m, inp, out, name=name):
            o = out[0] if isinstance(out, tuple) else out
            store[name] = o.detach().float().cpu()
        hooks.append(mods[name].register_forward_hook(hook))
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()
    store["logits"] = out.logits.detach().float().cpu()
    return store


out_path = sys.argv[1]
torch.manual_seed(0)
cfg = HFConfig(**TINY, attn_implementation="eager")
model = Qwen3ForCausalLM(cfg).eval()
ids = torch.randint(0, 1024, (1, 7), generator=torch.Generator().manual_seed(1))
with torch.no_grad():
    gen = model.generate(ids, max_new_tokens=16, do_sample=False)
cap32 = capture(model, ids)
model_bf = Qwen3ForCausalLM(cfg).eval().to(torch.bfloat16)
model_bf.load_state_dict(model.state_dict())
with torch.no_grad():
    gen_bf = model_bf.generate(ids, max_new_tokens=16, do_sample=False)
capbf = capture(model_bf, ids)
torch.save({"sd": {k: v.clone() for k, v in model.state_dict().items()}, "ids": ids, "gen": gen, "gen_bf16": gen_bf,
            "tiny": TINY, "cap32": cap32, "capbf": capbf, "watch": WATCH}, out_path)
print("HF fp32 gen:", gen[0].tolist())
print("HF bf16 gen:", gen_bf[0].tolist())
print("HF fp32 vs bf16 per-module max|d|:", {k: round(float((cap32[k] - capbf[k]).abs().max()), 4) for k in cap32})
print("saved", out_path)
