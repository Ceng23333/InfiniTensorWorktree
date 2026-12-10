"""infinitorch v3 — fresh plan-and-execute client (shim v3, M0 fresh tree).

M0 state: leaf ports + stubs only. The ported suites in tests/ must fail RED
against this tree for the right reason: missing implementation
(NotImplementedError / missing module member), never a missing/broken test.

Pattern (spec: notes/MILESTONE-shim-v3-static-kv-20261207.md): the HF file is
read, not executed — state_dict keys, config and shapes are parsed from it; its
forward semantics are carried by the plan template and validated against
golden refs (refs/). No tier ladder, no coverage accounting, no sync pairs,
no `owner=` bookkeeping — the mechanisms are structurally absent (G-M1-3).
"""
__version__ = "3.0.0a0.m0"

from . import device, dtype  # ported leaves (M1 slot, pattern-neutral)


def _m0_stub(name):
    def _stub(*args, **kwargs):
        raise NotImplementedError(
            f"infinitorch v3 M0 stub: {name} is not implemented yet (fresh tree; lands in a later milestone)")
    return _stub


# M1: tensor core on foreign handles (POD ForeignTensor; to_torch symmetric from day one)
Tensor = _m0_stub("Tensor")
from_blob = _m0_stub("from_blob")
cuda = _m0_stub("cuda")
selftest = _m0_stub("selftest")
reset_coverage = _m0_stub("reset_coverage")
