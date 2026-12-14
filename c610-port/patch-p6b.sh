#!/bin/bash
# P6b port patch v2 — RE-RUNNABLE: files already carrying _DEV_TYPE are skipped.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214/tree
python3 - "$FX" <<'PYEOF'
import sys, os
FX = sys.argv[1]

INSERT = ("import os as _os\n"
          "_DEV_TYPE = _os.environ.get(\"INFINITORCH_DEVICE_TYPE\", \"mars\")"
          "  # C610 port P6b: device type env-selected\n\n")

def insert_before_first_import(src):
    lines = src.splitlines(keepends=True)
    for i, ln in enumerate(lines):
        if ln.startswith("import ") or ln.startswith("from "):
            return "".join(lines[:i]) + INSERT + "".join(lines[i:])
    raise RuntimeError("no import line found")

def patch(path, reps):
    full = os.path.join(FX, path)
    src = open(full).read()
    if "_DEV_TYPE" in src:
        print(f"skip (already patched): {path}")
        return
    bak = full + ".orig-p6b"
    if not os.path.exists(bak):
        open(bak, "w").write(src)
    src = insert_before_first_import(src)
    for old, new, n in reps:
        c = src.count(old)
        assert c == n, (path, old[:60], c, n)
        src = src.replace(old, new)
    open(full, "w").write(src)
    print(f"patched {path}")

patch("infinitorch/device.py", [
    ('_ALIAS = {"cuda": "mars", "nvidia": "mars", "metax": "mars", "mars": "mars", "cpu": "cpu"}',
     '_ALIAS = {"cuda": _DEV_TYPE, "nvidia": _DEV_TYPE, "metax": _DEV_TYPE, '
     '"mars": _DEV_TYPE, "qy": _DEV_TYPE, "cpu": "cpu"}', 1),
    ('self.type, self.index = "mars", type',
     'self.type, self.index = _DEV_TYPE, type', 1),
    ('if self.type not in ("mars", "cpu"):',
     'if self.type not in (_DEV_TYPE, "cpu"):', 1),
    ('self.index = (0 if self.type == "mars" else None) if index is None else builtins.int(index)',
     'self.index = (0 if self.type == _DEV_TYPE else None) if index is None else builtins.int(index)', 1),
    ('return device("mars", torch.cuda.current_device())',
     'return device(_DEV_TYPE, torch.cuda.current_device())', 1),
])
patch("infinitorch/cuda.py", [
    ('infinicore.set_device(infinicore.device("mars", idx))',
     'infinicore.set_device(infinicore.device(_DEV_TYPE, idx))', 1),
])
patch("infinitorch/tensor.py", [
    ('sdev = _device("mars", t.device.index) if t.is_cuda else _device("cpu")',
     'sdev = _device(_DEV_TYPE, t.device.index) if t.is_cuda else _device("cpu")', 1),
    ('device = _device("mars", _torch.cuda.current_device()) if _torch.cuda.is_available() else _device("cpu")',
     'device = _device(_DEV_TYPE, _torch.cuda.current_device()) if _torch.cuda.is_available() else _device("cpu")', 1),
])
patch("infinitorch/ni.py", [
    ('SUPPORTED_DEVICES = ("mars", "cuda")',
     'SUPPORTED_DEVICES = (_DEV_TYPE, "cuda")', 1),
    ('canon = name if name in supported else ("mars" if name == "cuda" else name)',
     'canon = name if name in supported else (_DEV_TYPE if name == "cuda" else name)', 1),
])
patch("infinitorch/qwen3.py", [
    ('_dtype_from_torch(pdt), _device("mars", int(ids.device.index or 0)))',
     '_dtype_from_torch(pdt), _device(_DEV_TYPE, int(ids.device.index or 0)))', 1),
])
patch("infinitorch/hf/models/qwen3.py", [
    ('_dtype_from_torch(pdt), _device("mars", int(ids.device.index or 0)))',
     '_dtype_from_torch(pdt), _device(_DEV_TYPE, int(ids.device.index or 0)))', 1),
    ('self.dev = f"mars:{device_index}"',
     'self.dev = f"{_DEV_TYPE}:{device_index}"', 1),
])
patch("infinitorch/services/graph/qwen3.py", [
    ('_dtype_from_torch(pdt), _device("mars", int(ids.device.index or 0)))',
     '_dtype_from_torch(pdt), _device(_DEV_TYPE, int(ids.device.index or 0)))', 1),
    ('self.dev = f"mars:{device_index}"',
     'self.dev = f"{_DEV_TYPE}:{device_index}"', 1),
])
patch("vendored_vllm/vllm_compat_il.py", [
    ('_dev = ic.device("mars", dev_idx)._underlying',
     '_dev = ic.device(_DEV_TYPE, dev_idx)._underlying', 1),
    ('_Dev("mars", dev_idx))',
     '_Dev(_DEV_TYPE, dev_idx))', 1),
])
print("P6B PATCH V2 OK")
PYEOF
cd $FX
mkdir -p patches
: > patches/c610-port-p6b.diff
for f in infinitorch/device.py infinitorch/cuda.py infinitorch/tensor.py infinitorch/ni.py infinitorch/qwen3.py infinitorch/hf/models/qwen3.py infinitorch/services/graph/qwen3.py vendored_vllm/vllm_compat_il.py; do
  [ -f $f.orig-p6b ] && diff -u $f.orig-p6b $f >> patches/c610-port-p6b.diff || true
done
echo P6B_V2_DONE
