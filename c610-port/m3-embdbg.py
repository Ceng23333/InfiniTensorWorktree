import sys

MODEL = "/opt/vllm_minicpm5/vllm_minicpm5/model.py"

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

patch(MODEL, "EMBDBG", [
    ("""            hidden_states = self.embed_input_ids(input_ids)
            residual = None""",
     """            hidden_states = self.embed_input_ids(input_ids)
            residual = None
            import os as _ose
            if _ose.environ.get("STOCKDBG") == "1":
                try:
                    _ef = hidden_states.detach().float().cpu()
                    print(f"[EMBDBG] embed out std={_ef.std().item():.5g} absmax={_ef.abs().max().item():.5g} "
                          f"row0={_ef[0, :4].tolist()} shape={tuple(_ef.shape)}", flush=True)
                except Exception:
                    pass"""),
])
print("ALL-DONE")
