import sys

P = "/opt/vllm_minicpm5/vllm_minicpm5/model.py"
src = open(P).read()
if "x0=" in src:
    print("ALREADY")
    sys.exit(0)
old = """                print(f"[STOCKDBG] dl{_dli} attn absmax={_a.abs().max().item():.4g} std={_a.std().item():.4g} resIN std={_r.std().item():.4g}", flush=True)"""
new = """                print(f"[STOCKDBG] dl{_dli} attn absmax={_a.abs().max().item():.4g} std={_a.std().item():.4g} resIN std={_r.std().item():.4g} "
                      f"a0={_a[0, :4].tolist()} x0={hidden_states0} r0={_r[0, :4].tolist()}", flush=True)"""
c = src.count(old)
assert c == 1, c
src = src.replace(old, new)
# capture hidden_states before self_attn overwrites it
old2 = """        _dli = MiniCPM5MoEDecoderLayer._dlc
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)"""
new2 = """        _dli = MiniCPM5MoEDecoderLayer._dlc
        hidden_states0 = hidden_states.detach().float().cpu()[0, :4].tolist()
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)"""
c2 = src.count(old2)
assert c2 == 1, c2
src = src.replace(old2, new2)
open(P, "w").write(src)
import ast
ast.parse(open(P).read())
print("VEC-PATCHED+SYNTAX_OK")
