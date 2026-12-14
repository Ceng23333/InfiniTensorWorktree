#!/bin/bash
# M3 patches: minicpm5_moe support on the refined base.
#  - vendored_vllm/vllm_minicpm5_model_v3.py (M8 flip, staged separately)
#  - shim_engine: AutoConfig (trust-remote-code), model_type from hf_config,
#    loader-check plans made MoE-aware (skip absent dense keys)
#  - vllm_compat_il: bind_vendored_model model_type dispatch +
#    INFINITORCH_SURFACE_MINICPM5_MOE capability flag (P13)
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
R=$FX/refined/repo
cp $FX/vllm_minicpm5_model_v3.py $R/vendored_vllm/vllm_minicpm5_model_v3.py
python3 - "$R" <<'PYEOF'
import sys
repo = sys.argv[1]

def patch(path, reps):
    p = f"{repo}/{path}"
    src = open(p).read()
    for old, new, n in reps:
        c = src.count(old)
        assert c == n, (path, old[:60], c, n)
        src = src.replace(old, new)
    open(p, "w").write(src)
    print("patched", path)

patch("shim_engine.py", [
    ('    from transformers import Qwen3Config',
     '    from transformers import AutoConfig', 1),
    ('        hf_cfg = Qwen3Config.from_pretrained(args["model_dir"])',
     '        hf_cfg = AutoConfig.from_pretrained(args["model_dir"],\n'
     '                                            trust_remote_code=True)', 1),
    ('        from transformers import AutoTokenizer, Qwen3Config',
     '        from transformers import AutoTokenizer, AutoConfig', 1),
    ('        hf_cfg = Qwen3Config.from_pretrained(model_dir)',
     '        hf_cfg = AutoConfig.from_pretrained(model_dir,\n'
     '                                            trust_remote_code=True)', 1),
    ('                self.model_type = "qwen3"',
     '                self.model_type = self.hf_config.get("model_type", "qwen3")', 1),
    ('        self.model_type = "qwen3"',
     '        self.model_type = self.hf_config.get("model_type", "qwen3")', 1),
    ('''        check_keys = [(f"model.layers.{li}.{sfx}", dim)
                      for li in sample for sfx, dim in _PLAN.items()]''',
     '''        check_keys = [(f"model.layers.{li}.{sfx}", dim)
                      for li in sample for sfx, dim in _PLAN.items()]
        check_keys = [k for k in check_keys if k[0] in weight_map]
        if not check_keys:
            raise RuntimeError("loader check: no sample keys present")''', 1),
    ('''                shard_file = weight_map.get(key)
                if shard_file is None:
                    raise RuntimeError(
                        f"loader check: {key} missing from checkpoint index")
                parts = []''',
     '''                shard_file = weight_map.get(key)
                if shard_file is None:
                    continue  # M3: MoE layers lack the dense-mlp sample keys
                parts = []''', 1),
])

patch("vendored_vllm/vllm_compat_il.py", [
    ('''        _sys.modules["vllm_compat_v3"] = _sys.modules[__name__]
        import importlib as _importlib
        mod = _importlib.import_module("vllm_qwen3_model_v3")
        if _TP_CFG is not None and _TP_CFG.tp_size > 1:
            mod.Qwen2MLP = TPQwen2MLP  # harness-side TP binding (no file edit)
        self.model = mod.Qwen3ForCausalLM(vllm_config=self.vllm_config)
        return self.model''',
     '''        _sys.modules["vllm_compat_v3"] = _sys.modules[__name__]
        import importlib as _importlib
        _mt = getattr(self.vllm_config.model_config.hf_config,
                      "model_type", "qwen3")
        if _mt == "minicpm5_moe":
            mod = _importlib.import_module("vllm_minicpm5_model_v3")
            model_cls = mod.MiniCPM5MoEForCausalLM
        else:
            mod = _importlib.import_module("vllm_qwen3_model_v3")
            model_cls = mod.Qwen3ForCausalLM
        if _TP_CFG is not None and _TP_CFG.tp_size > 1:
            mod.Qwen2MLP = TPQwen2MLP  # harness-side TP binding (no file edit)
        self.model = model_cls(vllm_config=self.vllm_config)
        return self.model''', 1),
    ('''    idxp = _os.path.join(model_dir, "model.safetensors.index.json")
    if not _os.path.exists(idxp):
        return []                       # single-file ckpt: dense Qwen3 sizes''',
     '''    idxp = _os.path.join(model_dir, "model.safetensors.index.json")
    if not _os.path.exists(idxp):
        return []                       # single-file ckpt: dense Qwen3 sizes
    if _os.environ.get("INFINITORCH_SURFACE_MINICPM5_MOE", "0") == "1":
        _cfgp0 = _os.path.join(model_dir, "config.json")
        if _os.path.exists(_cfgp0) and _json.load(open(_cfgp0)).get(
                "model_type") == "minicpm5_moe":
            return []  # M3 (P13): operator-asserted implemented minicpm5 surface''', 1),
])
print("M3 PATCHES OK")
PYEOF
python3 -c "import ast; ast.parse(open('$R/shim_engine.py').read()); ast.parse(open('$R/vendored_vllm/vllm_compat_il.py').read()); ast.parse(open('$R/vendored_vllm/vllm_minicpm5_model_v3.py').read()); print('SYNTAX_OK')"
echo M3_PATCH_DONE
