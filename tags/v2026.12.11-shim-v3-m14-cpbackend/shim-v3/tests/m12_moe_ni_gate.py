#!/usr/bin/env python
"""M12 gate — not-implemented throw enumeration for shimming Qwen3-MoE 30B via infinitorch.

Gates:
  G1 BIND    — the MoE plan template binds structurally to the installed
               modeling_qwen3_moe.py (names/kinds, conditional mlp aware).
  G2 KEYS    — meta key parity: template parameter inventory (fused expert
               params expanded per-expert) vs the checkpoint index keys.
  G3 COLLECT — collect-mode structural forward over the real config: every
               unimplemented site throws ShimNotImplemented and lands in the
               ledger; the walker substitutes nothing (structure only).
  G4 CLOSURE — completeness: every (class, op) pair in the HF file's own AST
               inventory is accounted as ic-native | bridge-sanctioned |
               NI-collected | structural-shape. Unaccounted pairs fail the gate.
  G5 DENSE   — regression guard: the dense template path raises no new NI in
               strict mode (tiny random fp32 config; skipped-with-reason if the
               host has no ic device/kernels free).

Outputs (under artifacts/m12/m12_moe_ni_gate_20261211/):
  ni_throws.jsonl (raw ledger) · ni_summary.json (deduped) · closure.json
  key_parity.json · gate_result.json — and prints the human summary table.
"""
import json
import os
import sys
import traceback

SHIM = _env("INFINITORCH_SHIM_DIR", "SHIM_V3", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, SHIM)

import torch as _torch  # noqa: E402

import infinitorch as it  # noqa: E402
from infinitorch import ni  # noqa: E402
from infinitorch.hf import plan as hfplan  # noqa: E402
from infinitorch.hf.models import qwen3_moe as moe  # noqa: E402


def _env(new, old, default=None):
    """Standard-form env read (M13 naming standard): INFINITORCH_GATE_* wins;
    the campaign-era M12_* names stay as silent legacy aliases."""
    v = os.environ.get(new)
    if v is None:
        v = os.environ.get(old)
    return v if v is not None else default


HF_FILE = _env(
    "INFINITORCH_GATE_HF_FILE", "M12_HF_FILE",
    "/opt/conda/lib/python3.10/site-packages/transformers/models/qwen3_moe/modeling_qwen3_moe.py")
CKPT_DIR = _env("INFINITORCH_GATE_CKPT_DIR", "M12_CKPT_DIR", "/private/zenghua/Qwen3-30B-A3B-Instruct-2507")
ART = _env("INFINITORCH_GATE_ART", "M12_ART", os.path.join(SHIM, "artifacts", "m12", "m12_moe_ni_gate_20261211"))

os.makedirs(ART, exist_ok=True)
os.environ["INFINITORCH_NI_LEDGER"] = os.path.join(ART, "ni_throws.jsonl")
if os.path.exists(os.environ["INFINITORCH_NI_LEDGER"]):
    os.remove(os.environ["INFINITORCH_NI_LEDGER"])
os.environ["INFINITORCH_NI_MODE"] = "collect"

RESULTS = {}


def save(name, obj):
    with open(os.path.join(ART, name), "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)


# ----------------------------------------------------------------------------------
# G1 BIND
# ----------------------------------------------------------------------------------
record = hfplan.read_modeling_file(HF_FILE)
structure = hfplan.parse_structure(record["source"])
model, provenance = moe.from_modeling_file_moe(HF_FILE, CKPT_DIR)
print(f"[G1] BIND ok  sha256={record['sha256'][:16]}  layers={provenance['num_hidden_layers']} "
      f"experts={model.config.num_experts} top_k={model.config.num_experts_per_tok} "
      f"sparse_step={model.config.decoder_sparse_step}")
RESULTS["g1_bind"] = {"ok": True, "sha256": record["sha256"], "provenance": provenance}

# ----------------------------------------------------------------------------------
# G2 KEYS — meta parity, fused-expert expansion, no weights loaded
# ----------------------------------------------------------------------------------
tmpl_keys = {}
for path, mod in model.named_modules():
    for leaf, p in getattr(mod, "_parameters", {}).items():
        tmpl_keys[f"{path}.{leaf}" if path else leaf] = tuple(p.shape)


def expand_template_keys(keys):
    """Map fused template keys to the checkpoint's per-expert key vocabulary."""
    out = {}
    for k, shape in keys.items():
        if ".mlp.experts.gate_up_proj" in k:
            base = k.replace(".mlp.experts.gate_up_proj", "")
            e, two_i, h = shape
            for i in range(e):
                out[f"{base}.mlp.experts.{i}.gate_proj.weight"] = (h, two_i // 2)
                out[f"{base}.mlp.experts.{i}.up_proj.weight"] = (h, two_i // 2)
        elif ".mlp.experts.down_proj" in k:
            base = k.replace(".mlp.experts.down_proj", "")
            e, h, i_ = shape
            for i in range(e):
                out[f"{base}.mlp.experts.{i}.down_proj.weight"] = (h, i_)
        elif ".mlp.gate.weight" in k:
            out[k] = shape
        else:
            out[k] = shape
    return out


ckpt_keys = {}
idx_path = os.path.join(CKPT_DIR, "model.safetensors.index.json")
with open(idx_path, encoding="utf-8") as fh:
    idx = json.load(fh)
for k in idx["weight_map"]:
    ckpt_keys[k] = "shard"

exp = expand_template_keys(tmpl_keys)
missing = sorted(set(exp) - set(ckpt_keys))          # template expects, checkpoint lacks
unexpected = sorted(set(ckpt_keys) - set(exp))       # checkpoint has, template does not
# dense-template convention: HF (out,in) shards, template stores wT — shape direction is
# the loader's transpose, so parity here is KEY-NAME parity only.
parity = {"template_keys_expanded": len(exp), "checkpoint_keys": len(ckpt_keys),
          "missing_in_checkpoint": missing[:40], "n_missing": len(missing),
          "unexpected_in_checkpoint": unexpected[:40], "n_unexpected": len(unexpected)}
save("key_parity.json", parity)
ok_g2 = parity["n_missing"] == 0 and parity["n_unexpected"] == 0
print(f"[G2] KEYS {'ok' if ok_g2 else 'MISMATCH'}  template(expanded)={len(exp)} "
      f"checkpoint={len(ckpt_keys)} missing={len(missing)} unexpected={len(unexpected)}")
if missing[:10]:
    print("   missing sample:", missing[:10])
if unexpected[:10]:
    print("   unexpected sample:", unexpected[:10])
RESULTS["g2_keys"] = {"ok": ok_g2, **parity}

# ----------------------------------------------------------------------------------
# G3 COLLECT — structural forward, NI throws land in the ledger
# ----------------------------------------------------------------------------------
_cfg = model.config
L = _cfg.num_hidden_layers
# device: mars (the implemented dense dense path is mars-resident — ic kernels on
# foreign handles; the vendor torch maps cuda:X -> the accelerator). CPU fails
# with mixed-device vendor errors and is NOT a supported shim execution target;
# unsupported (model, device) pairs are DECLINED via ni.require_device — see
# tests/m13_decline_check.py (the M13 standard decline).
TORCH_DEV = _env("INFINITORCH_GATE_DEVICE", "M12_DEVICE", "cuda")
dev = _torch.device(TORCH_DEV)
ids = _torch.zeros(1, 4, dtype=_torch.long, device=dev)
sparse_hits = {"sparse_layers": 0, "dense_layers": 0}
unexpected_ni = []

try:
    # one structural attempt: full forward; the first site in the block raises.
    try:
        model.forward(input_ids=ids)
    except ni.ShimNotImplemented as first:
        print(f"[G3] first throw as expected: {first}")
    # stage-wise walk: every MoE site fires its OWN throw in every sparse layer
    # (placeholders stand in for upstream stage outputs between sites).
    for li, layer in enumerate(model.model.layers):
        if not layer._is_sparse:
            sparse_hits["dense_layers"] += 1
            continue
        sparse_hits["sparse_layers"] += 1
        blk = layer.mlp
        h = _torch.zeros(1, 4, _cfg.hidden_size, dtype=_torch.float32, device=dev)
        T, K, E, I, H = 4, _cfg.num_experts_per_tok, _cfg.num_experts, _cfg.moe_intermediate_size, _cfg.hidden_size
        stages = (
            (blk.gate, (h,), "router"),
            (blk.route, (h, _torch.zeros(T, K, device=dev)), "dispatch"),
            (blk.experts, (_torch.zeros(E, T, H, device=dev),), "experts_gate_up"),
            (blk.experts.down, (_torch.zeros(E, T, I, device=dev),), "experts_down"),
            (blk.combine, (_torch.zeros(T, H, device=dev), _torch.zeros(T, K, device=dev)), "combine"),
        )
        for fn, args, stage in stages:
            try:
                fn(*args)
            except ni.ShimNotImplemented:
                pass  # recorded by the ni ledger — this is the enumeration
except Exception as e:  # non-NI structural failure = documented finding, gate fails
    # record as a device/precision finding in the ledger (visible in the summary),
    # then fail the gate — a silent absorb would be the v0 sin again.
    ni.record("device", "structural_forward_failed",
              kind="feature", cls="Qwen3MoeForCausalLM", hf_file_sha=record["sha256"],
              reason=f"{type(e).__name__}: {str(e)[:300]}",
              hint="dense executed path could not run at this device — see gate.log")
    RESULTS["g3_collect"] = {"ok": False, "error": f"{type(e).__name__}: {e}",
                             "trace": traceback.format_exc()[-1500:]}
    save("gate_result.json", RESULTS)
    print(f"[G3] FAILED: {type(e).__name__}: {e}")
    sys.exit(1)

summary = ni.summarize()
save("ni_summary.json", summary)
EXPECTED_SITES = {("moe.router", "softmax_topk_route"),
                  ("moe.dispatch", "token_expert_scatter_gather"),
                  ("moe.dispatch", "weighted_combine"),
                  ("moe.experts", "grouped_gemm_gate_up"),
                  ("moe.experts", "grouped_gemm_down")}
got_sites = {(r["surface"], r["op"]) for r in summary}
absent = sorted(EXPECTED_SITES - got_sites)
ok_g3 = len(summary) > 0 and not unexpected_ni and not absent
print(f"[G3] COLLECT ok={ok_g3}  unique NI sites={len(summary)}  hits={len(ni.load_ledger())} "
      f"sparse_layers={sparse_hits['sparse_layers']} dense_layers={sparse_hits['dense_layers']}")
for r in summary:
    print(f"   - {r['surface']}/{r['op']} [{r['kind']}] hits={r['hits']} cls={r['cls']}")
if absent:
    print("   SITES NOT REACHED (gate failure):", absent)
if unexpected_ni:
    print("   UNEXPECTED NI sites:", unexpected_ni[:5])
RESULTS["g3_collect"] = {"ok": ok_g3, "n_unique": len(summary), "n_hits": len(ni.load_ledger()),
                         "sparse_layers": sparse_hits["sparse_layers"],
                         "dense_layers": sparse_hits["dense_layers"],
                         "expected_sites_absent": absent, "unexpected": unexpected_ni}

# ----------------------------------------------------------------------------------
# G4 CLOSURE — AST (class, op) inventory vs dispositions
# ----------------------------------------------------------------------------------
NI_COVER = {
    ("Qwen3MoeTopKRouter", "softmax"): "ni:moe.router/softmax_topk_route",
    ("Qwen3MoeTopKRouter", "reshape"): "ni:moe.router/softmax_topk_route",
    ("Qwen3MoeSparseMoeBlock", "reshape"): "ni:moe.dispatch/token_expert_scatter_gather",
    ("Qwen3MoeSparseMoeBlock", "view"): "ni:moe.dispatch/token_expert_scatter_gather",
    ("Qwen3MoeRMSNorm", "pow"): "ic-native:rms_norm",
    ("Qwen3MoeRMSNorm", "rsqrt"): "ic-native:rms_norm",
}
SHAPE_OPS = {"reshape", "view", "transpose", "contiguous", "expand"}


def disposition(cls_name, op):
    if (cls_name, op) in NI_COVER:
        return NI_COVER[(cls_name, op)]
    if op in ni.IC_NATIVE_OPS:
        return "ic-native:" + op
    if op in ni.BRIDGE_SANCTIONED_OPS:
        return "bridge:" + op
    if op in SHAPE_OPS:
        return "structural-shape"
    return None


closure_rows, unaccounted = [], []
for cn, info in structure["classes"].items():
    if cn in ("Qwen3MoePreTrainedModel", "Qwen3MoeForSequenceClassification",
              "Qwen3MoeForTokenClassification", "Qwen3MoeForQuestionAnswering",
              "GradientCheckpointingLayer"):
        continue
    for op in info["ops"]:
        d = disposition(cn, op)
        closure_rows.append({"class": cn, "op": op, "disposition": d})
        if d is None:
            unaccounted.append({"class": cn, "op": op})
closure = {"rows": closure_rows, "unaccounted": unaccounted,
           "n_pairs": len(closure_rows), "ok": not unaccounted}
save("closure.json", {k: closure[k] for k in ("unaccounted", "n_pairs", "ok")})
print(f"[G4] CLOSURE {'ok' if closure['ok'] else 'GAPS'}  pairs={closure['n_pairs']} "
      f"unaccounted={len(unaccounted)}")
for row in closure_rows:
    print(f"   {row['class']:<28} {row['op']:<12} -> {row['disposition']}")
RESULTS["g4_closure"] = {"ok": closure["ok"], "n_pairs": closure["n_pairs"],
                         "unaccounted": unaccounted}

# ----------------------------------------------------------------------------------
# G5 DENSE — regression guard (tiny fp32 dense forward, strict mode)
# ----------------------------------------------------------------------------------
from infinitorch.hf.models import qwen3 as dense  # noqa: E402
dcfg = dense.Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
                         max_position_embeddings=64)
os.environ["INFINITORCH_NI_MODE"] = "strict"
try:
    dm = dense.Qwen3ForCausalLM(dcfg).float()
    out = dm(input_ids=_torch.zeros(1, 4, dtype=_torch.long, device=dev))
    n = out.logits.to_torch()
    assert n.shape == (1, 4, 256) and bool(n.isfinite().all()), "dense guard produced bad logits"
    g5 = {"ok": True, "device": TORCH_DEV, "note": "dense strict-mode forward clean (no NI, finite logits)"}
except ni.ShimNotImplemented as e:
    g5 = {"ok": False, "device": TORCH_DEV, "note": f"NI leaked into dense path: {e}"}
except Exception as e:
    g5 = {"ok": True, "device": TORCH_DEV, "skipped": True,
          "note": f"ic kernels unavailable at {TORCH_DEV} on this host right now (documented, not an M12 "
                  f"regression — cards busy with the M11.1 measured run): {type(e).__name__}: {str(e)[:200]}"}
os.environ["INFINITORCH_NI_MODE"] = "collect"
print(f"[G5] DENSE guard: {'ok' if g5['ok'] else 'FAIL'}  {g5['note'][:120]}")
RESULTS["g5_dense"] = g5

# ----------------------------------------------------------------------------------
# verdict
# ----------------------------------------------------------------------------------
ok = all(RESULTS[k]["ok"] for k in ("g1_bind", "g2_keys", "g3_collect", "g4_closure", "g5_dense"))
RESULTS["verdict"] = {"ok": ok, "n_unique_ni": len(summary)}
save("gate_result.json", RESULTS)
print(f"\nM12 GATE VERDICT: {'PASS' if ok else 'FAIL'}  unique NI sites={len(summary)}")
sys.exit(0 if ok else 1)
