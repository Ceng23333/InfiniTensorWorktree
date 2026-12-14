import sys

P = sys.argv[1]
src = open(P).read()
if "X0DUMP" in src:
    print("ALREADY")
    sys.exit(0)

old = """                        print(f"[HFDBG] L{_li} gsig mean={_g.mean().item():.4f} min={_g.min().item():.4f} max={_g.max().item():.4f} "
                              f"gpre mean={gate_score.float().mean().item():.4g} min={gate_score.float().min().item():.4g} max={gate_score.float().max().item():.4g} "
                              f"x_std={_xx.std().item():.4g} x_absmax={_xx.abs().max().item():.4g}", flush=True)"""
new = """                        print(f"[HFDBG] L{_li} gsig mean={_g.mean().item():.4f} min={_g.min().item():.4f} max={_g.max().item():.4f} "
                              f"gpre mean={gate_score.float().mean().item():.4g} min={gate_score.float().min().item():.4g} max={gate_score.float().max().item():.4g} "
                              f"x_std={_xx.std().item():.4g} x_absmax={_xx.abs().max().item():.4g} "
                              f"x0={[round(v, 4) for v in _xx[0, :4].tolist()]}", flush=True)
            if _osh.environ.get("HFDBG") == "1" and self.layer_idx <= 2:
                try:
                    _ao = attn_output.detach().float().cpu()
                    print(f"[HFDBG] L{self.layer_idx} ATTNG out_absmax={_ao.abs().max().item():.4g} "
                          f"out_std={_ao.std().item():.4g} "
                          f"ao0={[round(v, 4) for v in _ao[0, :4].tolist()]}", flush=True)
                except Exception:
                    pass"""
c = src.count(old)
assert c == 1, c
src = src.replace(old, new)
open(P, "w").write(src)
import ast
ast.parse(open(P).read())
print("X0DUMP-PATCHED+SYNTAX_OK")
