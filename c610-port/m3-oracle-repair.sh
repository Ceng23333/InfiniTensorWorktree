#!/bin/bash
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
sudo -n docker rm -f c610-m3-oracle >/dev/null 2>&1 || true
bash /tmp/r1/runner-m3-oracle-sdbg.sh > /tmp/r1/bootT.out 2>&1 &
BPID=$!
sleep 12
# container is starting; apply all patches while it boots (files live in the layer)
sudo -n docker exec c610-m3-oracle python3 - <<'PYEOF'
p = "/opt/vllm_minicpm5/vllm_minicpm5/model.py"
src = open(p).read()
if "STOCKDBG" not in src:
    old1 = """        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states, residual = layer(positions, hidden_states, residual)"""
    new1 = """        import os as _osd
        _sd = _osd.environ.get("STOCKDBG") == "1"
        for _sli, layer in enumerate(islice(self.layers, self.start_layer, self.end_layer)):
            hidden_states, residual = layer(positions, hidden_states, residual)
            if _sd:
                try:
                    _t = residual.detach().float().cpu()
                    print(f"[STOCKDBG] L{_sli} res_std={_t.std().item():.4g} res_absmax={_t.abs().max().item():.4g}", flush=True)
                except Exception:
                    pass"""
    assert src.count(old1) == 1
    src = src.replace(old1, new1)
    old2 = """    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)"""
    new2 = """    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        import os as _osd
        lg = self.logits_processor(self.lm_head, hidden_states)
        if _osd.environ.get("STOCKDBG") == "1":
            try:
                _lg = lg.detach().float().cpu()
                _top = _lg[-1].topk(5)
                print(f"[STOCKDBG] logits top5 ids={_top.indices.tolist()} vals={[round(v, 2) for v in _top.values.tolist()]}", flush=True)
            except Exception:
                pass
        return lg"""
    assert src.count(old2) == 1
    src = src.replace(old2, new2)
old_dl = """        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual"""
new_dl = """        MiniCPM5MoEDecoderLayer._dlc = getattr(MiniCPM5MoEDecoderLayer, "_dlc", -1) + 1
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        import os as _osd2
        if _osd2.environ.get("STOCKDBG") == "1":
            try:
                _a = hidden_states.detach().float().cpu()
                _r = residual.detach().float().cpu()
                print(f"[STOCKDBG] dl{MiniCPM5MoEDecoderLayer._dlc} attn absmax={_a.abs().max().item():.4g} std={_a.std().item():.4g} resIN std={_r.std().item():.4g}", flush=True)
            except Exception:
                pass
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        if _osd2.environ.get("STOCKDBG") == "1":
            try:
                _m = hidden_states.detach().float().cpu()
                _r2 = residual.detach().float().cpu()
                print(f"[STOCKDBG] dl{MiniCPM5MoEDecoderLayer._dlc} mlp absmax={_m.abs().max().item():.4g} std={_m.std().item():.4g} resOUT std={_r2.std().item():.4g}", flush=True)
            except Exception:
                pass
        return hidden_states, residual"""
c = src.count(old_dl)
assert c == 1, ("dl", c)
src = src.replace(old_dl, new_dl)
old_cls = """class MiniCPM5MoEDecoderLayer(nn.Module):
    def __init__"""
assert src.count(old_cls) == 1
src = src.replace(old_cls, """class MiniCPM5MoEDecoderLayer(nn.Module):
    _dlc = -1
    def __init__""")
old_moe = """        return final_hidden_states.squeeze(0) if is_input_1d else final_hidden_states"""
new_moe = """        import os as _osd3
        if _osd3.environ.get("STOCKDBG") == "1":
            try:
                _fm = final_hidden_states.detach().float().cpu()
                print(f"[STOCKDBG] moeOUT absmax={_fm.abs().max().item():.4g} std={_fm.std().item():.4g}", flush=True)
            except Exception:
                pass
        return final_hidden_states.squeeze(0) if is_input_1d else final_hidden_states"""
c = src.count(old_moe)
assert c == 1, ("moe", c)
src = src.replace(old_moe, new_moe)
open(p, "w").write(src)
import ast
ast.parse(open(p).read())
print("ALL-PATCHED")
p2 = "/usr/local/lib/python3.12/dist-packages/vllm/entrypoints/openai/chat_completion/serving.py"
src2 = open(p2).read()
if "ANCHOR" not in src2:
    old3 = """            prompt_token_ids = self._extract_prompt_components(engine_input).token_ids"""
    new3 = """            prompt_token_ids = self._extract_prompt_components(engine_input).token_ids
            print("[ANCHOR] chat ids =", list(prompt_token_ids)[:40], flush=True)"""
    assert src2.count(old3) == 1
    src2 = src2.replace(old3, new3)
    open(p2, "w").write(src2)
    print("ANCHOR-APPLIED")
else:
    print("ANCHOR-ALREADY")
PYEOF
wait $BPID 2>/dev/null || true
grep -e READY -e HEALTH /tmp/r1/bootT.out | head -2
for i in $(seq 1 40); do
  sleep 10
  if curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null 2>&1; then echo "READY after ~$((i*10))s"; break; fi
done
bash /tmp/r1/m3-oracle-anchor.sh >/dev/null 2>&1
FX=/home/admin01/workspace_c610/shim-freeze-20261214
grep -e "STOCKDBG] dl" -e "STOCKDBG] moeOUT" -e ANCHOR $FX/m3_oracle_serve.log | awk "!seen[\$0]++" | head -14
echo REPAIR-DONE