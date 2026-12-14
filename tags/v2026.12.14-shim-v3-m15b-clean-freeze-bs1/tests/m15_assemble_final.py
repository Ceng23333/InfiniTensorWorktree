"""M15 final gate_result assembly (numbers from the executed stages)."""
import json

S = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
final = {
    "g_0_ruleset_bench": "PASS (rc=0 17:03:47, M15_RULESET_DONE)",
    "g_a_seam_fid128": {
        "verdict": "PASS (rc=0 20:52:31)",
        "instance": "vllm (ruleset), fallback decode",
        "probe": "10/10, 0 errors, 1280 tok, p50 182.54 ms/tok",
        "same_day_reference": "BP-TP1 native entry graphs-off: 10/10, 0 errors, 28.64 ms/tok",
        "kernel_bound_datum": "first run (exposure runtime): 10/10, 0 errors, 196.66 ms/tok",
    },
    "g_b_seam_hf_fid128": {
        "verdict": "PASS (rc=0 20:59:07)",
        "instance": "hf (from_modeling_file), fallback decode",
        "probe": "10/10, 0 errors, 1280 tok, p50 230.09 ms/tok",
        "delta_note": "v-vs-h near-tie forks recorded in proto A/B",
    },
    "g_r_campaign_rerun": {
        "verdict": "PASS (rc=0 21:12:47)",
        "r1_captured_tp": "declines+bind+fid128 PASS, in-band vs M11.1 25.15 +-8%",
        "r2_native": "restored runtime, graph-on+tune4: 10/10, 0 errors, p50 19.25 ms/tok (band <= 31.89)",
        "exposure_regression_note": "first R2 attempt on the hand-rebuilt runtime failed the ctor (ic->infinilm enum crossing); runtime restored per R-D bisect; R1 stood (no boundary crossing)",
    },
    "markers": ["M15_RULESET_DONE", "M15_HOSTED_DONE", "M15_NATIVERUN_DONE",
                "M15_CPRERUN_DONE", "M15_DONE"],
    "verdict": "PASS",
}
json.dump(final, open(S + "/artifacts/m15/gate_result_final.json", "w"), indent=1)
print("final gate_result written; verdict:", final["verdict"])
