#!/bin/bash
# STOCK components: per-layer attn/mlp/entry/residual stats (env STOCKDBG).
set -e
sudo -n docker start c610-m3-oracle >/dev/null 2>&1 || true
sleep 5
sudo -n docker exec c610-m3-oracle bash -c '
python3 - "$0" <<PYEOF
import sys
p = "/opt/vllm_minicpm5/vllm_minicpm5/model.py"
src = open(p).read()
old = """        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual"""
new = """        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        import os as _osd2
        if _osd2.environ.get("STOCKDBG") == "1":
            try:
                _a = hidden_states.detach().float().cpu()
                _r = residual.detach().float().cpu()
                print(f"[STOCKDBG] dl {extract_layer_index(self.prefix)} attn absmax={_a.abs().max().item():.4g} std={_a.std().item():.4g} resIN std={_r.std().item():.4g}", flush=True)
            except Exception:
                pass
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        if _osd2.environ.get("STOCKDBG") == "1":
            try:
                _m = hidden_states.detach().float().cpu()
                _r2 = residual.detach().float().cpu()
                print(f"[STOCKDBG] dl {extract_layer_index(self.prefix)} mlp absmax={_m.abs().max().item():.4g} std={_m.std().item():.4g} resOUT std={_r2.std().item():.4g}", flush=True)
            except Exception:
                pass
        return hidden_states, residual"""
c = src.count(old)
assert c == 1, c
src = src.replace(old, new)
open(p, "w").write(src)
print("STOCKDL-PATCHED")
PYEOF
import ast
ast.parse(open("/opt/vllm_minicpm5/vllm_minicpm5/model.py").read())
print("SYNTAX_OK")
'
sudo -n docker restart c610-m3-oracle >/dev/null
for i in $(seq 1 40); do
  sleep 10
  if curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null 2>&1; then echo "READY after ~$((i*10))s"; break; fi
done
bash /tmp/r1/m3-oracle-anchor.sh >/dev/null 2>&1
grep -e "STOCKDBG] dl" /home/admin01/workspace_c610/shim-freeze-20261214/m3_oracle_serve.log | awk "!seen[\$0]++" | head -12
