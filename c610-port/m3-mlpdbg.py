import sys

P = sys.argv[1]
src = open(P).read()
if "MLPDBG" in src:
    print("ALREADY")
    sys.exit(0)

old = """        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states"""
new = """        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        import os as _osm
        if _osm.environ.get("HFDBG") == "1" and self.layer_idx <= 1:
            try:
                _m = hidden_states.detach().float().cpu()
                print(f"[MLPDBG] L{self.layer_idx} mlp absmax={_m.abs().max().item():.4g} "
                      f"std={_m.std().item():.4g} "
                      f"m0={[round(v, 4) for v in _m[0, :4].tolist()]}", flush=True)
            except Exception:
                pass
        hidden_states = residual + hidden_states
        return hidden_states"""
c = src.count(old)
assert c == 1, c
src = src.replace(old, new)
open(P, "w").write(src)
import ast
ast.parse(open(P).read())
print("MLPDBG-PATCHED+SYNTAX_OK")
