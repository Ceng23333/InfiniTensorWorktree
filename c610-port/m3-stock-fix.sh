#!/bin/bash
set -e
sudo -n docker start c610-m3-oracle >/dev/null 2>&1 || true
sleep 5
# fix the broken dl patch: replace self.prefix with a layer counter
sudo -n docker exec c610-m3-oracle python3 - <<'PYEOF'
p = "/opt/vllm_minicpm5/vllm_minicpm5/model.py"
src = open(p).read()
src = src.replace('print(f"[STOCKDBG] dl {extract_layer_index(self.prefix)} attn',
                  'print(f"[STOCKDBG] dl {MiniCPM5MoEDecoderLayer._dlc} attn')
src = src.replace('print(f"[STOCKDBG] dl {extract_layer_index(self.prefix)} mlp',
                  'print(f"[STOCKDBG] dl {MiniCPM5MoEDecoderLayer._dlc} mlp')
src = src.replace('''        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        import os as _osd2
        if _osd2.environ.get("STOCKDBG") == "1":''',
                  '''        MiniCPM5MoEDecoderLayer._dlc = getattr(MiniCPM5MoEDecoderLayer, "_dlc", -1) + 1
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        import os as _osd2
        if _osd2.environ.get("STOCKDBG") == "1":''')
src = src.replace('''class MiniCPM5MoEDecoderLayer(nn.Module):
    def __init__''', '''class MiniCPM5MoEDecoderLayer(nn.Module):
    _dlc = -1
    def __init__''')
# MoE output dump in SparseMoeBlock.forward
old = """        return final_hidden_states.squeeze(0) if is_input_1d else final_hidden_states"""
new = """        import os as _osd3
        if _osd3.environ.get("STOCKDBG") == "1":
            try:
                _fm = final_hidden_states.detach().float().cpu()
                print(f"[STOCKDBG] moeOUT absmax={_fm.abs().max().item():.4g} std={_fm.std().item():.4g}", flush=True)
            except Exception:
                pass
        return final_hidden_states.squeeze(0) if is_input_1d else final_hidden_states"""
c = src.count(old)
assert c == 1, c
src = src.replace(old, new)
open(p, "w").write(src)
print("STOCKFIX-PATCHED")
import ast
ast.parse(open(p).read())
print("SYNTAX_OK")
PYEOF
sudo -n docker restart c610-m3-oracle >/dev/null
for i in $(seq 1 40); do
  sleep 10
  if curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null 2>&1; then echo "READY after ~$((i*10))s"; break; fi
done
bash /tmp/r1/m3-oracle-anchor.sh >/dev/null 2>&1
FX=/home/admin01/workspace_c610/shim-freeze-20261214
grep -e "STOCKDBG] dl" -e "STOCKDBG] moeOUT" -e ANCHOR $FX/m3_oracle_serve.log | awk "!seen[\$0]++" | head -16
echo STOCKFIX-DONE