"""M15 W3' seam smoke — the production LLM API with model_backend="shim"
(cache_type="paged", TP1 graphs-off) hosting the M15 instances at 8B.

The seam: model_runner slots ShimInferEngine (shim-v3/shim_engine.py) into
the InferEngine position; the INFINILM_SHIM_BACKEND=1 processor emits the
E1 bundle; the seam engine runs the confirmed provider face.
"""
import os
import sys

os.environ.setdefault(
    "INFINITORCH_SHIM_ROOT",
    "/private/zenghua/worktrees-xstream-20261207/shim-v3")
os.environ.setdefault("INFINILM_SHIM_BACKEND", "1")
os.environ.setdefault("INFINITORCH_M15_INSTANCE",
                      os.environ.get("INFINITORCH_M15_INSTANCE", "vllm"))

MODEL = os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-8B")
OUT = sys.argv[1] if len(sys.argv) > 1 else \
    "/private/zenghua/worktrees-xstream-20261207/shim-v3/artifacts/m15/" \
    "seam_smoke.json"

import json
import time

from infinilm.llm import LLM
from infinilm.llm.sampling_params import SamplingParams

t0 = time.time()
llm = LLM(
    model_path=MODEL,
    tensor_parallel_size=1,
    cache_type="paged",
    num_blocks=128,
    block_size=256,
    max_batch_size=1,
    enable_graph=False,            # B6 committed regime: graphs-off
    enable_prefix_caching=False,   # the M4-S1 guard
    model_backend="shim",          # the L1 seam (model_runner M4-S1/W13)
    skip_load=True,                # the seam loads its own weights
)
print(f"[m15-seam-smoke] engine up {time.time() - t0:.0f}s", flush=True)

PROMPTS = ["The capital of France is",
           "Qwen3 is a large language model developed by"]
t0 = time.time()
outs = llm.generate(prompts=PROMPTS,
                    sampling_params=SamplingParams(max_tokens=64,
                                                   temperature=0.0))
wall = time.time() - t0

reqs = []
for prompt, o in zip(PROMPTS, outs):
    text = getattr(o, "text", None)
    if text is None and getattr(o, "outputs", None):
        text = o.outputs[0].text
    reqs.append({"prompt": prompt, "text": text})
    print(f"[m15-seam-smoke] {prompt!r} -> {text!r}", flush=True)

sane_v = reqs and all("Paris" in (r["text"] or "")[:24] for r in reqs[:1])
res = {"verdict": "PASS" if sane_v else "FAIL", "wall_s": round(wall, 1),
       "requests": reqs, "model": MODEL,
       "instance": os.environ.get("INFINITORCH_M15_INSTANCE", "vllm")}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print(f"[m15-seam-smoke] saved {OUT}")
print(f"[m15-seam-smoke] VERDICT: {res['verdict']}")
sys.exit(0 if res["verdict"] == "PASS" else 1)
