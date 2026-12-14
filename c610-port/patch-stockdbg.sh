#!/bin/bash
# STOCKDBG: per-layer residual norms + logits top5 inside the STOCK model.
set -e
sudo -n docker exec c610-m3-oracle bash -c '
F=/opt/vllm_minicpm5/vllm_minicpm5/model.py
cp $F $F.orig-stockdbg 2>/dev/null || true
python3 - "$F" <<PYEOF
import sys
p = sys.argv[1]
src = open(p).read()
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
c1 = src.count(old1)
assert c1 == 1, c1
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
c2 = src.count(old2)
assert c2 == 1, c2
src = src.replace(old2, new2)
open(p, "w").write(src)
print("STOCKDBG-PATCHED")
PYEOF
'
sudo -n docker exec c610-m3-oracle python3 -c "import ast; ast.parse(open('/opt/vllm_minicpm5/vllm_minicpm5/model.py').read()); print('SYNTAX_OK')"
echo STOCKDBG_DONE