import sys

P = sys.argv[1]
src = open(P).read()
if "HFDBG" in src:
    print("ALREADY")
    sys.exit(0)

old = """        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
"""
new = """        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        import os as _osh
        if _osh.environ.get("HFDBG") == "1":
            _li = self.layer_idx
            if _li <= 2:
                try:
                    _g = torch.sigmoid(gate_score.float()).detach().cpu()
                    _xx = hidden_states.detach().float().cpu()
                    print(f"[HFDBG] L{_li} gsig mean={_g.mean().item():.4f} min={_g.min().item():.4f} max={_g.max().item():.4f} "
                          f"gpre mean={gate_score.float().mean().item():.4g} min={gate_score.float().min().item():.4g} max={gate_score.float().max().item():.4g} "
                          f"x_std={_xx.std().item():.4g} x_absmax={_xx.abs().max().item():.4g}", flush=True)
                except Exception:
                    pass
"""
c = src.count(old)
assert c == 1, c
src = src.replace(old, new)
open(P, "w").write(src)
import ast
ast.parse(open(P).read())
print("HFDBG-PATCHED+SYNTAX_OK")
