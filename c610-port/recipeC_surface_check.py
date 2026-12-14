"""C610 port proof — Recipe C mechanics on Qwen3-8B, precisely.

Adapted from tests/gg_serve_surface_check.py @ freeze 54c9ea48
(CPU-only: no cards, no server — safe while GPUs 0/1 are tenanted).

Assertions:
  1. dense Qwen3-8B (the productive model): serve_surface_decline -> []
     (boot proceeds unchanged).  <-- the "Recipe C on Qwen3-8B" gate
  2a. single-file checkpoint (local minicpm5 pytorch_model.bin): -> []
        by contract ("single-file ckpt: dense Qwen3 sizes") — records WHY
        the local MoE does not decline.
  2b. synthetic sharded MoE index (qwen3_moe, 2 layers, mechanics-only —
        C610 has no real MoE sharded ckpt): decline raises
        ShimNotImplemented with router + grouped_gemm classes,
        rows land in the NI ledger (negative-path mechanics work).
Prints SERVE_SURFACE_CHECK_PASS / FAIL.
"""
import json
import os
import sys
import tempfile

STAGE = os.environ.get("GG_STAGE", "/fx/tree")   # container mount of the freeze tree
UNIFIED_IL = "/uni/InfiniLM/python"              # unified-20261117 IL: infinicore wrapper matching the qy .so
for p in reversed([STAGE, f"{STAGE}/vendored_vllm", f"{STAGE}/InfiniLM/python", UNIFIED_IL]):
    sys.path.insert(0, p)

import vllm_compat_il as vc_il  # noqa: E402
from transformers import Qwen3Config, AutoConfig  # noqa: E402
from infinitorch.ni import summarize  # noqa: E402
import infinitorch  # noqa: E402

print("vllm_compat_il from:", vc_il.__file__)
print("infinitorch from:", infinitorch.__file__)

B8 = "/models/Qwen3-8B"
MOE_SINGLE = "/models/minicpm5.16a3.v0314"
MOE_SYN = "/fx/synthetic-moe-idx"

ok = True

# 1) dense 8B -> [] (proceed unchanged)
r8 = vc_il.serve_surface_decline(Qwen3Config.from_pretrained(B8), B8)
print(f"dense-8B decline list: {r8}")
ok &= (r8 == [])

# 2a) single-file ckpt -> [] by contract
r1f = vc_il.serve_surface_decline(AutoConfig.from_pretrained(MOE_SINGLE, trust_remote_code=True), MOE_SINGLE)
print(f"single-file minicpm5 decline list: {r1f}   (contract: no index -> no classification)")
ok &= (r1f == [])

# 2b) synthetic sharded MoE index -> structured raise + NI ledger rows
tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False).name
os.environ["INFINITORCH_NI_LEDGER"] = tmp
try:
    vc_il.serve_surface_decline(AutoConfig.from_pretrained(MOE_SYN), MOE_SYN)
    print("synthetic MoE: NO RAISE - FAIL")
    ok = False
except Exception as e:
    print(f"synthetic MoE raised: {type(e).__name__}: {str(e)[:400]}")
    ok &= ("ShimNotImplemented" in type(e).__name__
           or "not implemented" in str(e))
rows = summarize(tmp)
for r in rows:
    print(f"  ledger: {r['surface']}/{r['op']} hits={r['hits']} hint={r.get('hint','')}")
got = {(r["surface"] + "/" + r["op"]) for r in rows}
ok &= {"moe.experts/grouped_gemm", "moe.router/softmax_topk_route"} <= got

print("SERVE_SURFACE_CHECK_" + ("PASS" if ok else "FAIL"))
