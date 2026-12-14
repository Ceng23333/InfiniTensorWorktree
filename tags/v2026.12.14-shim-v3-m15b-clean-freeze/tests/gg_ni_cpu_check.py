"""gg_ni_cpu_check.py — CPU-only integration check for the NI contract on the
productive (seam) serving entry. SAFE TO RUN DURING MEASURED PHASES: no cards,
no ht-smi, no server — the M12 NI-gate discipline.

Stages:
  1. NI machinery live on this host: a controlled throw → ledger row →
     deduped summary (write/read-back round-trip).
  2. Serve-surface audit of the file the productive entry binds
     (vendored_vllm/vllm_qwen3_model_v3.py), AST-walked:
       - the import flip is INTACT (infinitorch as torch; _torch/_F aliases
         only — no bare torch import that would bypass the shim);
       - every bridge-op call site is within the M8-sanctioned allowlist;
       - therefore 0 NI-class ops → a serve run's ledger must read
         diag_ni_rows=0 (Recipe C on the productive entry).
Run:  bash-safe via env_v3.sh; PYTHONPATH needs the shim-v3 root.
"""
import ast
import json
import os
import sys
import tempfile

W = "/private/zenghua/worktrees-xstream-20261207"
S = f"{W}/shim-v3"
sys.path.insert(0, S)

from infinitorch.ni import (ShimNotImplemented, require_device,  # noqa: E402
                            summarize)

SERVED_FILE = f"{S}/vendored_vllm/vllm_qwen3_model_v3.py"
# The M8-recorded sanctioned bridge math for THIS file (vendoring diff +
# notes/M8-probe.md): everything the served model may run on the torch view.
ALLOWLIST = {"cat", "ones", "silu", "softmax", "where", "tensor", "zeros",
             "equal", "float32", "bfloat16", "int64", "int32"}
verdict = {"stages": []}

# ---- stage 1: NI machinery live (throw → ledger → summary) ---------------
tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False).name
os.environ["INFINITORCH_NI_LEDGER"] = tmp
st1 = {"stage": "machinery", "ok": False}
try:
    try:
        require_device("cpu")   # cpu has no ic kernels on this build
        raise AssertionError("require_device('cpu') did NOT raise")
    except ShimNotImplemented as e:
        st1.update(surface=e.surface, op=e.op, kind=e.kind, msg=str(e)[:80])
    rows = summarize(tmp)
    assert len(rows) == 1 and rows[0]["surface"] == "device" \
        and rows[0]["hits"] == 1 and rows[0]["hint"], rows
    st1["ok"] = True
    st1["ledger_roundtrip"] = "throw → row → deduped summary OK"
finally:
    os.unlink(tmp)
verdict["stages"].append(st1)

# ---- stage 2: serve-surface audit (AST, CPU-only) -------------------------
st2 = {"stage": "serve_surface", "file": SERVED_FILE, "ok": False}
tree = ast.parse(open(SERVED_FILE).read())
imports = set()
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        imports.update(a.name for a in node.names)
    elif isinstance(node, ast.ImportFrom):
        imports.add(node.module or "")
# flip intact: infinitorch aliased as torch; torch only as _torch/_F; no bare torch
flip_infinitorch = False
torch_aliased = False
bare_torch = False
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        for a in node.names:
            if a.name == "infinitorch" and a.asname == "torch":
                flip_infinitorch = True
            if a.name in ("torch", "torch.nn.functional") and a.asname == "_torch":
                torch_aliased = True
            if a.name == "torch" and a.asname is None:
                bare_torch = True
    elif isinstance(node, ast.ImportFrom):
        if node.module == "torch" and node.level == 0:
            bare_torch = True   # from torch import … — unaliased bridge bypass
st2["flip_intact"] = flip_infinitorch and torch_aliased and not bare_torch
st2["bare_torch_import"] = bare_torch
# bridge-op call sites: Attribute calls rooted at _torch / _F
bridge = set()
for node in ast.walk(tree):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        root = node.func.value
        if isinstance(root, ast.Name) and root.id in ("_torch", "_F"):
            bridge.add(node.func.attr)
unknown = sorted(bridge - ALLOWLIST)
st2["bridge_ops_used"] = sorted(bridge)
st2["bridge_ops_unsanctioned"] = unknown
st2["ni_class_ops"] = len(unknown)      # the completeness number for the file
st2["ok"] = (not bare_torch) and st2["flip_intact"] and not unknown
verdict["stages"].append(st2)

verdict["verdict"] = ("PASS — NI machinery live on host; served model file: "
                      "flip intact, 0 NI-class bridge ops → serve-run ledger "
                      "must read diag_ni_rows=0" if st1["ok"] and st2["ok"]
                      else "FAIL — see stages")
print(json.dumps(verdict, indent=1))
out = f"{S}/artifacts/gg/ni_cpu_check_20261214.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(verdict, open(out, "w"), indent=1)
print("artifact:", out)
sys.exit(0 if st1["ok"] and st2["ok"] else 1)
