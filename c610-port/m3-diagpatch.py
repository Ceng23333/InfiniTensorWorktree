import sys

P = sys.argv[1]
src = open(P).read()
if "PATCHED-MODULE-LOADED" in src:
    print("ALREADY")
    sys.exit(0)

old = """        cos, sin = position_embeddings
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
                    print(f"[HFDBG] L{_li} gsig mean={_g.mean().item():.4f} gpre mean={gate_score.float().mean().item():.4g} "
                          f"x_std={_xx.std().item():.4g} x0={[round(v, 4) for v in _xx[0, :4].tolist()]}", flush=True)
                except Exception as _e:
                    print(f"[HFDBG] L{_li} dump failed: {_e!r}", flush=True)
"""
c = src.count(old)
assert c == 1, c
src = src.replace(old, new)
old2 = """        if inputs_embeds is None:
            inputs_embeds: torch.Tensor = self.embed_tokens(input_ids)
"""
new2 = """        print("PATCHED-MODULE-LOADED: forward entered", flush=True)
        if inputs_embeds is None:
            inputs_embeds: torch.Tensor = self.embed_tokens(input_ids)
"""
c2 = src.count(old2)
assert c2 == 1, c2
src = src.replace(old2, new2)
open(P, "w").write(src)
import ast
ast.parse(open(P).read())
print("DIAG-PATCHED+SYNTAX_OK")
