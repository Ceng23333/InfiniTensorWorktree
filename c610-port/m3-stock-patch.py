import sys

def patch(p, marker, pairs):
    src = open(p).read()
    if marker in src:
        print(f"{p}: ALREADY")
        return
    for old, new in pairs:
        c = src.count(old)
        assert c == 1, (p, old[:60], c)
        src = src.replace(old, new)
    open(p, "w").write(src)
    import ast
    ast.parse(open(p).read())
    print(f"{p}: PATCHED+SYNTAX_OK")

MODEL = "/opt/vllm_minicpm5/vllm_minicpm5/model.py"
SERVING = "/usr/local/lib/python3.12/dist-packages/vllm/entrypoints/openai/chat_completion/serving.py"

patch(MODEL, "STOCKDBG", [
    ("""        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states, residual = layer(positions, hidden_states, residual)""",
     """        import os as _osd
        _sd = _osd.environ.get("STOCKDBG") == "1"
        for _sli, layer in enumerate(islice(self.layers, self.start_layer, self.end_layer)):
            hidden_states, residual = layer(positions, hidden_states, residual)
            if _sd:
                try:
                    _t = residual.detach().float().cpu()
                    print(f"[STOCKDBG] L{_sli} res_std={_t.std().item():.4g} res_absmax={_t.abs().max().item():.4g}", flush=True)
                except Exception:
                    pass"""),
    ("""    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)""",
     """    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        import os as _osd
        lg = self.logits_processor(self.lm_head, hidden_states)
        if _osd.environ.get("STOCKDBG") == "1":
            try:
                _lg = lg.detach().float().cpu()
                _top = _lg[-1].topk(5)
                print(f"[STOCKDBG] logits top5 ids={_top.indices.tolist()} vals={[round(v, 2) for v in _top.values.tolist()]}", flush=True)
            except Exception:
                pass
        return lg"""),
    ("""class MiniCPM5MoEDecoderLayer(nn.Module):
    def __init__""",
     """class MiniCPM5MoEDecoderLayer(nn.Module):
    _dlc = -1
    def __init__"""),
    ("""        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual""",
     """        MiniCPM5MoEDecoderLayer._dlc = getattr(MiniCPM5MoEDecoderLayer, "_dlc", -1) + 1
        _dli = MiniCPM5MoEDecoderLayer._dlc
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        import os as _osd2
        if _osd2.environ.get("STOCKDBG") == "1":
            try:
                _a = hidden_states.detach().float().cpu()
                _r = residual.detach().float().cpu()
                print(f"[STOCKDBG] dl{_dli} attn absmax={_a.abs().max().item():.4g} std={_a.std().item():.4g} resIN std={_r.std().item():.4g}", flush=True)
            except Exception:
                pass
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        if _osd2.environ.get("STOCKDBG") == "1":
            try:
                _m = hidden_states.detach().float().cpu()
                _r2 = residual.detach().float().cpu()
                print(f"[STOCKDBG] dl{_dli} mlp absmax={_m.abs().max().item():.4g} std={_m.std().item():.4g} resOUT std={_r2.std().item():.4g}", flush=True)
            except Exception:
                pass
        return hidden_states, residual"""),
    ("""        return final_hidden_states.squeeze(0) if is_input_1d else final_hidden_states""",
     """        import os as _osd3
        if _osd3.environ.get("STOCKDBG") == "1":
            try:
                _fm = final_hidden_states.detach().float().cpu()
                print(f"[STOCKDBG] moeOUT absmax={_fm.abs().max().item():.4g} std={_fm.std().item():.4g}", flush=True)
            except Exception:
                pass
        return final_hidden_states.squeeze(0) if is_input_1d else final_hidden_states"""),
])

patch(SERVING, "ANCHOR", [
    ("""            prompt_token_ids = self._extract_prompt_components(engine_input).token_ids""",
     """            prompt_token_ids = self._extract_prompt_components(engine_input).token_ids
            print("[ANCHOR] chat ids =", list(prompt_token_ids)[:40], flush=True)"""),
])
print("ALL-DONE")
