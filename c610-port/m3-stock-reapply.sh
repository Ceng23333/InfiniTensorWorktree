#!/bin/bash
# Re-apply STOCKDBG + ANCHOR patches to the (re)created oracle container.
set -e
sudo -n docker exec c610-m3-oracle bash -c '
python3 - "$0" <<PYEOF
import sys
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
    open(p, "w").write(src)
    print("STOCKDBG-REAPPLIED")
else:
    print("STOCKDBG-ALREADY")
p2 = "/usr/local/lib/python3.12/dist-packages/vllm/entrypoints/openai/chat_completion/serving.py"
src2 = open(p2).read()
if "ANCHOR" not in src2:
    old3 = """            prompt_token_ids = self._extract_prompt_components(engine_input).token_ids"""
    new3 = """            prompt_token_ids = self._extract_prompt_components(engine_input).token_ids
            print("[ANCHOR] chat ids =", list(prompt_token_ids)[:40], flush=True)"""
    assert src2.count(old3) == 1
    src2 = src2.replace(old3, new3)
    open(p2, "w").write(src2)
    print("ANCHOR-REAPPLIED")
else:
    print("ANCHOR-ALREADY")
import ast
ast.parse(open(p).read()); ast.parse(open(p2).read())
print("SYNTAX_OK")
PYEOF
'
sudo -n docker restart c610-m3-oracle >/dev/null
for i in $(seq 1 40); do
  sleep 10
  if curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null 2>&1; then echo "READY after ~$((i*10))s"; break; fi
done
bash /tmp/r1/m3-oracle-anchor.sh >/dev/null 2>&1
echo ===STOCK-TRACE===
grep -e STOCKDBG -e ANCHOR /home/admin01/workspace_c610/shim-freeze-20261214/m3_oracle_serve.log | tail -34
