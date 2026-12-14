import sys

P = sys.argv[1]
src = open(P).read()
old = """        import os as _osm
        if _osm.environ.get("HFDBG") == "1" and self.layer_idx <= 1:
            try:
                _m = hidden_states.detach().float().cpu()
                print(f"[MLPDBG] L{self.layer_idx} mlp absmax={_m.abs().max().item():.4g} "
                      f"std={_m.std().item():.4g} "
                      f"m0={[round(v, 4) for v in _m[0, :4].tolist()]}", flush=True)
            except Exception:
                pass"""
new = """        import os as _osm
        globals()["_MLPDBG_N"] = globals().get("_MLPDBG_N", [0])
        _MN = globals()["_MLPDBG_N"]
        _MN[0] += 1
        _mli = _MN[0] - 1
        if _osm.environ.get("HFDBG") == "1" and _mli <= 1:
            try:
                _m = hidden_states.detach().float().cpu()
                print(f"[MLPDBG] L{_mli} mlp absmax={_m.abs().max().item():.4g} "
                      f"std={_m.std().item():.4g} "
                      f"m0={[round(v, 4) for v in _m[0, :4].tolist()]}", flush=True)
            except Exception:
                pass"""
c = src.count(old)
assert c == 1, c
src = src.replace(old, new)
open(P, "w").write(src)
import ast
ast.parse(open(P).read())
print("MLPFIX-PATCHED+SYNTAX_OK")
