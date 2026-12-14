#!/usr/bin/env python3
"""M2: minicpm5 serve-surface classification on the resharded checkpoint.

Runs the REFINED stack's serve_surface_decline against
/models/minicpm5.16a3.v0314-st (sharded, index present -> classification
active). Expect the fail-closed class list = the M3 TODO list:
  moe.router/softmax_topk_route, moe.experts/grouped_gemm,
  moe.dispatch/token_expert_scatter_gather (shared_expert keys).
"""
import json
import os
import sys
import tempfile

REPO = os.environ.get("C610_REPO", "/fx/refined/repo")
UNIFIED_IL = "/uni/InfiniLM/python"
for p in reversed([REPO, f"{REPO}/InfiniTorch", f"{REPO}/InfiniTorch/infinitorch",
                   f"{REPO}/vendored_vllm", f"{REPO}/InfiniLM/python", UNIFIED_IL]):
    sys.path.insert(0, p)

import vllm_compat_il as vc_il  # noqa: E402
from transformers import AutoConfig  # noqa: E402
from infinitorch.ni import summarize  # noqa: E402

M5 = "/models/minicpm5.16a3.v0314-st"
tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False).name
os.environ["INFINITORCH_NI_LEDGER"] = tmp
try:
    vc_il.serve_surface_decline(AutoConfig.from_pretrained(M5, trust_remote_code=True), M5)
    print("minicpm5-st: NO RAISE — NOT EXPECTED (MoE surface should decline)")
except Exception as e:
    print(f"minicpm5-st raised: {type(e).__name__}")
    print(str(e)[:600])
rows = summarize(tmp)
print(f"=== NI ledger TODO list ({len(rows)} classes) ===")
for r in rows:
    print(f"  {r['surface']}/{r['op']} hits={r['hits']} hint={r.get('hint','')}")
with open("/fx/artifacts/c610/minicpm5/m2_ni_todo.json", "w") as f:
    json.dump(rows, f, indent=1)
print("M2_DECLINE_CLASSIFIED")
