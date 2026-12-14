import sys

P = sys.argv[1]
src = open(P).read()
old = """                    _xx = hidden_states.detach().float().cpu()
                    print(f"[HFDBG] L{_li} gsig mean={_g.mean().item():.4f} gpre mean={gate_score.float().mean().item():.4g} "
                          f"x_std={_xx.std().item():.4g} x0={[round(v, 4) for v in _xx[0, :4].tolist()]}", flush=True)"""
new = """                    _xx = hidden_states.detach().float().cpu()
                    print(f"[HFDBG] L{_li} gsig mean={_g.mean().item():.4f} gpre mean={gate_score.float().mean().item():.4g} "
                          f"x_std={_xx.std().item():.4g} x0={[round(v, 4) for v in _xx[0, 0, :4].tolist()]}", flush=True)"""
c = src.count(old)
assert c == 1, c
src = src.replace(old, new)
old2 = """                _ao = attn_output.detach().float().cpu()
                print(f"[HFDBG] L{self.layer_idx} ATTNG out_absmax={_ao.abs().max().item():.4g} "
                      f"out_std={_ao.std().item():.4g} "
                      f"ao0={[round(v, 4) for v in _ao[0, :4].tolist()]}", flush=True)"""
new2 = """                _ao = attn_output.detach().float().cpu()
                print(f"[HFDBG] L{self.layer_idx} ATTNG out_absmax={_ao.abs().max().item():.4g} "
                      f"out_std={_ao.std().item():.4g} "
                      f"ao0={[round(v, 4) for v in _ao[0, 0, :4].tolist()]}", flush=True)"""
c2 = src.count(old2)
assert c2 == 1, c2
src = src.replace(old2, new2)
open(P, "w").write(src)
import ast
ast.parse(open(P).read())
print("IDX-FIXED+SYNTAX_OK")
