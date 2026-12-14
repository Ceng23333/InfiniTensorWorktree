"""M15 E2 A/B — kernel-bound V tokens vs the G-0 fallback fiducial."""
import json
import sys

G0 = ("/private/zenghua/worktrees-xstream-20261207/shim-v3/artifacts/m15/"
      "m15_il_provider_gate_20261213/proto_fiducial.json")
K = ("/private/zenghua/worktrees-xstream-20261207/shim-v3/artifacts/m15/"
     "m15_e2_kernel/proto_kernel.json")

g0 = json.load(open(G0))
k = json.load(open(K))
gv = {r["req"]: r["tokens"] for r in g0["instances"]["V_vllm_shim_ruleset"]["requests"]}
kv = {r["req"]: r["tokens"] for r in k["instances"]["V_vllm_shim_ruleset"]["requests"]}
gh = {r["req"]: r["tokens"] for r in g0["instances"]["H_hf_bound"]["requests"]}
kh = {r["req"]: r["tokens"] for r in k["instances"]["H_hf_bound"]["requests"]}

out = {"verdict": k["verdict"], "il_kernel": k.get("il_kernel"),
       "adapter_steps": k["instances"]["V_vllm_shim_ruleset"]["adapter_proof"]["steps"],
       "ab": {}}
for tag, a, b in (("V_kernel_vs_fallback", gv, kv),
                  ("H_regress_check", gh, kh)):
    for req in a:
        n = min(len(a[req]), len(b[req]))
        fork = next((i for i in range(n) if a[req][i] != b[req][i]), None)
        out["ab"][f"{tag}:{req}"] = {
            "equal_prefix": fork is None, "first_fork_step": fork,
            "fallback_len": len(a[req]), "kernel_len": len(b[req])}
print(json.dumps(out, indent=1))
json.dump(out, open("/private/zenghua/worktrees-xstream-20261207/shim-v3/"
                    "artifacts/m15/m15_e2_kernel/ab_vs_fallback.json", "w"),
          indent=1)
