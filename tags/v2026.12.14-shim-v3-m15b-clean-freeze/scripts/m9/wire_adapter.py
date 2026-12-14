#!/usr/bin/env python
"""M9 adapter wiring — make vllm_compat_v3 stubs consult M9_PARALLEL when set.
Idempotent; backup vllm_compat_v3.py.bak-M9P (first time). TP1 default
behavior stays bit-identical (M9_PARALLEL None -> frozen literals)."""
import os
import shutil
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/vendored_vllm/vllm_compat_v3.py"
src = open(P).read()

if "M9_PARALLEL" in src:
    print("already wired")
    sys.exit(0)

bak = P + ".bak-M9P"
if not os.path.exists(bak):
    shutil.copy2(P, bak)
    print("backup ->", bak)

OLD = """_PP = _GroupStub()


def get_pp_group():
    return _PP


def get_tensor_model_parallel_world_size():
    return 1"""

NEW = """_PP = _GroupStub()
M9_PARALLEL = None  # set via m9_parallel.install_into_compat (TP>1)


def get_pp_group():
    if M9_PARALLEL is not None:
        return _PP  # install_into_compat replaces this module global
    return _PP


def get_tensor_model_parallel_world_size():
    if M9_PARALLEL is not None:
        return M9_PARALLEL.tp_size
    return 1"""

if OLD not in src:
    print("WIRE_FAIL: anchor not found")
    sys.exit(1)

open(P, "w").write(src.replace(OLD, NEW, 1))
print("WIRED_OK")
