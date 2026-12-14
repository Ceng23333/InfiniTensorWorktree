"""gg_serve_surface_check.py — CPU-only gate test for the serve-surface
decline integration (Recipe C / PLAN-GG-serve-surface-decline-20261214.md).
SAFE DURING MEASURED PHASES: no cards, no server.

Asserts:
  1. dense Qwen3-8B (the productive model): serve_surface_decline → []
     (boot proceeds unchanged).
  2. Qwen3-MoE 30B: decline raises ShimNotImplemented listing the
     not-implemented kernel/feature classes (router 48, grouped_gemm 18432),
     and rows land in the NI ledger.
"""
import os
import sys
import tempfile

STAGE = os.environ.get("GG_STAGE", "")   # e.g. /tmp/ggstage — staged copies first
LIVE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
paths = ([STAGE, f"{STAGE}/vendored_vllm"] if STAGE else []) + \
        [LIVE, f"{LIVE}/vendored_vllm"]
for p in reversed(paths):                # insert(0) each → first listed wins
    sys.path.insert(0, p)

import vllm_compat_il as vc_il  # noqa: E402
from transformers import Qwen3Config  # noqa: E402
from infinitorch.ni import summarize  # noqa: E402
print("vllm_compat_il from:", vc_il.__file__)

B8 = "/private/zenghua/Qwen3-8B"
MOE = "/private/zenghua/Qwen3-30B-A3B-Instruct-2507"

ok = True

# 1) dense 8B → [] (proceed unchanged)
r8 = vc_il.serve_surface_decline(Qwen3Config.from_pretrained(B8), B8)
print(f"dense-8B decline list: {r8}")
ok &= (r8 == [])

# 2) MoE 30B → ShimNotImplemented with the class list + ledger rows
tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False).name
os.environ["INFINITORCH_NI_LEDGER"] = tmp
try:
    vc_il.serve_surface_decline(Qwen3Config.from_pretrained(MOE), MOE)
    print("MoE-30B: NO RAISE — FAIL")
    ok = False
except Exception as e:
    print(f"MoE-30B raised: {type(e).__name__}: {str(e)[:200]}")
    ok &= ("ShimNotImplemented" in type(e).__name__
           or "not implemented" in str(e))
    ok &= "18480" in str(e)          # the unmapped-key total in the raise
rows = summarize(tmp)
for r in rows:
    print(f"  ledger: {r['surface']}/{r['op']} hits={r['hits']} hint={r['hint']}")
got = {(r["surface"] + "/" + r["op"]): r for r in rows}
ok &= "moe.experts/grouped_gemm" in got and "moe.router/softmax_topk_route" in got
ok &= all(r["hits"] == 1 for r in rows)   # one recording per class per throw
ok &= all("18432" in r.get("detail", "") for r in rows
          if r["op"] == "grouped_gemm")
os.unlink(tmp)

print("SERVE_SURFACE_CHECK_" + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
