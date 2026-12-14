import sys

P = sys.argv[1]
src = open(P).read()
if "HFDBG" in src:
    print("ALREADY")
    sys.exit(0)

pairs = []
pairs.append((
    """        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
""",
    """        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        import os as _osh
        if _osh.environ.get("HFDBG") == "1":
            _li = self.layer_idx
            if _li <= 2:
                try:
                    _g = torch.sigmoid(gate_score.float()).detach().cpu()
                    _xx = hidden_states.detach().float().cpu()
                    print(f"[HFDBG] L{_li} gsig mean={_g.mean().item():.4f} gpre mean={gate_score.float().mean().item():.4g} "
                          f"x_std={_xx.std().item():.4g} x0={[round(v, 4) for v in _xx[0, :4].tolist()]}", flush=True)
                except Exception:
                    pass
"""))
pairs.append((
    """        attn_output = self.o_proj(attn_output)
""",
    """        import os as _osh2
        if _osh2.environ.get("HFDBG") == "1" and self.layer_idx <= 2:
            try:
                _ao = attn_output.detach().float().cpu()
                print(f"[HFDBG] L{self.layer_idx} ATTNG out_absmax={_ao.abs().max().item():.4g} "
                      f"out_std={_ao.std().item():.4g} "
                      f"ao0={[round(v, 4) for v in _ao[0, :4].tolist()]}", flush=True)
            except Exception:
                pass
        attn_output = self.o_proj(attn_output)
"""))

for old, new in pairs:
    c = src.count(old)
    assert c == 1, (old[:60], c)
    src = src.replace(old, new)
open(P, "w").write(src)
import ast
ast.parse(open(P).read())
print("COMBINED-PATCHED+SYNTAX_OK")
