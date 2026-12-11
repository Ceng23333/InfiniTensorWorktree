"""infinitorch v3 ni — not-implemented throw discipline (M12).

Contract (M12, gated by the Qwen3-MoE 30B shim attempt): any shim code path
that reaches a kernel or feature the shim does not implement MUST throw a
structured ShimNotImplemented — never silently fall back to torch math, never
die with an opaque error. Every throw is recorded into a JSONL ledger so one
collect-mode run enumerates the COMPLETE missing surface.

Modes (env INFINITORCH_NI_MODE):
  strict  (default) — ni_raise() always raises; callers do not catch.
  collect           — raises still happen (the gate's structural walker catches
                      at module boundaries and substitutes nothing), and the
                      ledger records; used only by enumeration drivers.
  silent is NOT a mode: the v0 sin this module exists to prevent.

The ledger is the deliverable: rows are deduped per (surface, op) with a hit
count, and closed against the AST op inventory of the HF file being shimmed
(completeness gate of M12).
"""
import json
import os
import threading

_ENV_MODE = "INFINITORCH_NI_MODE"
_ENV_LEDGER = "INFINITORCH_NI_LEDGER"

_LEDGER_LOCK = threading.Lock()


class ShimNotImplemented(NotImplementedError):
    """Structured not-implemented signal from the shim.

    Carries everything the M12 summary needs: WHERE (surface/op/cls), WHY
    (reason), WHAT TO BUILD (hint), and the PROVENANCE (hf_file_sha256 of the
    modeling file whose shim attempt reached this site).
    """

    def __init__(self, surface, op, *, kind="kernel", cls="", reason="", hint="", hf_file_sha="", detail=""):
        self.surface = str(surface)
        self.op = str(op)
        self.kind = str(kind)          # kernel | feature | dtype | cache | precision
        self.cls = str(cls)            # template class that hit the site
        self.reason = str(reason)
        self.hint = str(hint)          # development pointer for the summary
        self.hf_file_sha = str(hf_file_sha)
        self.detail = str(detail)
        parts = [f"[{self.surface}/{self.op}]"]
        if self.cls:
            parts.append(f"({self.cls})")
        parts.append(self.reason or "not implemented in the shim")
        if self.detail:
            parts.append(f"detail={self.detail}")
        super().__init__(" ".join(parts))


def mode():
    return os.environ.get(_ENV_MODE, "strict")


def ledger_path():
    return os.environ.get(_ENV_LEDGER)


def _record(entry):
    path = ledger_path()
    if not path:
        return
    with _LEDGER_LOCK:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def ni_raise(surface, op, *, kind="kernel", cls="", reason="", hint="", hf_file_sha="", detail=""):
    """Record and raise the structured not-implemented signal. Always raises."""
    exc = ShimNotImplemented(surface, op, kind=kind, cls=cls, reason=reason,
                             hint=hint, hf_file_sha=hf_file_sha, detail=detail)
    _record({"surface": exc.surface, "op": exc.op, "kind": exc.kind, "cls": exc.cls,
             "reason": exc.reason, "hint": exc.hint, "hf_file_sha": exc.hf_file_sha,
             "detail": exc.detail, "mode": mode()})
    raise exc


def record(surface, op, *, kind="feature", cls="", reason="", hint="", hf_file_sha="", detail=""):
    """Ledger-only row (no raise) — for diagnostic findings that are NI-adjacent
    (e.g. device/precision gaps surfaced while walking the implemented path)."""
    _record({"surface": str(surface), "op": str(op), "kind": str(kind), "cls": str(cls),
             "reason": str(reason), "hint": str(hint), "hf_file_sha": str(hf_file_sha),
             "detail": str(detail), "mode": mode()})


# --------------------------------------------------------------------------------------
# device support (standard form) — the (model, device) decline of record
# --------------------------------------------------------------------------------------
# The implemented surface runs on the accelerator ("mars" devices; the vendor
# torch wheel maps cuda:N -> the accelerator). CPU has no ic kernels on this
# build: a shim attempt targeting it is DECLINED here, with the structured
# signal, instead of dying later in a vendor mixed-device error.
SUPPORTED_DEVICES = ("mars", "cuda")


def require_device(device, *, supported=SUPPORTED_DEVICES, surface="runtime"):
    """Decline an unsupported device with the structured NI signal.

    `device` may be a torch.device, an infinitorch device, or a string
    ("cuda:0", "mars:0", "cpu"). Accepts the vendor mapping cuda:* <-> mars:*.
    Raises ShimNotImplemented(surface="device") for anything else — the
    standard decline for unsupported (model, device) pairs.
    """
    if isinstance(device, str):
        name, index = device.lower(), None
    else:
        name = str(getattr(device, "type", device)).lower()
        index = getattr(device, "index", None)
    canon = name if name in supported else ("mars" if name == "cuda" else name)
    if canon in supported:
        return canon
    ni_raise(
        "device", f"{name}:{index}" if index is not None else name,
        kind="feature",
        reason=f"device '{name}' has no implemented shim surface (no ic kernels; "
               f"vendor ops would fail on mixed devices)",
        hint=f"supported devices: {', '.join(supported)} (cuda:N is mapped to the "
             f"accelerator); run the shim on a free accelerator card",
        detail=f"requested={device!r}")


def load_ledger(path=None):
    """Rows as emitted (ordered, with repeats — the raw evidence)."""
    path = path or ledger_path()
    rows = []
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def summarize(path=None):
    """Deduped (surface, op) view with first-site metadata and hit counts."""
    out = {}
    for r in load_ledger(path):
        key = (r["surface"], r["op"])
        if key not in out:
            out[key] = dict(r)
            out[key]["hits"] = 0
        out[key]["hits"] += 1
    return sorted(out.values(), key=lambda r: (r["surface"], r["op"]))


# --------------------------------------------------------------------------------------
# The implemented-surface registry (for the M12 completeness closure)
# --------------------------------------------------------------------------------------
# ic-native kernels reachable through infinitorch today (tensor.py / nn.functional).
IC_NATIVE_OPS = {
    "matmul": "ic matmul_ on foreign handles (equal-rank GEMM; B1-fork stride rule)",
    "rms_norm": "ic rms_norm_, 2-D rows only (carried B5 rule)",
    "embedding": "ic embedding_ row gather",
    "silu_and_mul": "ic silu_and_mul_ fused [gate|up]",
    "add": "ic add_ (equal shapes; no broadcast)",
    "mul": "ic mul_ (equal shapes)",
    "silu": "ic silu_ (captured-path form; eager template uses bridge silu)",
    "copy": "ic copy_ (the arena append primitive)",
    "view": "ic views: view/as_strided/narrow/permute/squeeze/unsqueeze/contiguous",
}
# Sanctioned bridge ops: exact-HF float math run on the zero-copy torch view
# (dense template M2 decision, documented per-op in hf/models/qwen3.py).
BRIDGE_SANCTIONED_OPS = {
    "softmax": "fp32 softmax on the bridge (eager attention)",
    "rope": "rotate_half + position tables on the bridge",
    "mask": "causal mask build on the bridge",
    "silu_bridged": "silu on the bridge inside MLP (exact rounding, deferred M4)",
    "residual_add": "residual adds on the bridge",
    "repeat_kv": "GQA repeat on the bridge",
    "argmax": "greedy argmax on the bridge",
    "arange": "position arange on the bridge",
    "cat": "rotate_half / KV-cat on the bridge",
    "pow": "rope inv_freq on the bridge",
    "rsqrt": "rms math on the bridge (fp32 head math)",
    "min": "mask fill value on the bridge",
    "full": "mask allocation on the bridge",
    "expand": "repeat_kv expand on the bridge",
    "reshape": "shape op via Tensor/torch view",
    "view": "shape op via Tensor/torch view",
    "transpose": "shape op via Tensor/torch view",
    "contiguous": "shape op via Tensor/torch view",
}
