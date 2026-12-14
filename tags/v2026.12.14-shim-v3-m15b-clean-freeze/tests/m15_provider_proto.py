#!/usr/bin/env python
"""M15 S2 prototype — the provider steps OUTSIDE the engine, 8B TP1.

Two instances on gm84 pieces + the shim-side IL paged pool (the stable
pool_source per F-M8-P1-7; the ENGINE-owned pool arrives with the C++ hook):

  V — vLLM-shim instance via the vllm_compat_il RULESET (import flip, zero
      model-file edits), driven in the PROVIDER-STEP SHAPE: the driver plays
      the mock engine, derives the forward_raw metadata bundle
      (block_tables / slot_mapping / past+total_kv / input_offsets /
      cu_seqlens) from the block-manager state, and calls
      RulesetProviderFace.step() -> token id.
      ADAPTER PROOF (per step): the StepContextFeed translation must equal
      the manager's own step_ctx (t0 / slots / table).
  H — HF-bound instance: qwen3.from_modeling_file(...) (zero edits, the
      Gate-A entry), its own greedy generate() (static arena cache).

PASS: every V step passes the adapter proof; BOTH instances produce sane
streams; per-request token fiducials land in proto_fiducial.json (the G-A /
G-B hosting gates must reproduce these bitwise). The V-vs-H delta is
RECORDED, not gated (different math paths — the QUICKSTART rule).

Usage: $PY tests/m15_provider_proto.py [--model /path] [--max-new N]
Artifacts: artifacts/m15/<tag>/proto_fiducial.json
"""
import argparse
import json
import os
import sys
import time
import traceback

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "tests"))

import m8_vllm_paged as m8   # noqa: E402

import torch as _torch       # noqa: E402
from infinitorch.nn.modules import set_param_dtype  # noqa: E402

EOS = (151645, 151643)
PROMPTS = [
    "The capital of France is",
    "Qwen3 is a large language model developed by",
]
BS = 256


def log(*a):
    print("[m15-proto]", *a, flush=True)


# ------------------------------------------------- provider-step loop (V)
def provider_step(face, svc, req, ids_new, past, proof_log):
    """One engine-shaped step: begin (manager allocs + bookkeeping), derive
    the forward_raw bundle IN THE ENGINE SHAPE (contiguous virtual block
    tables + absolute slot_mapping — exactly what the real InfiniLM engine
    feeds via forward_raw, tests-server proven), face.step() -> token id,
    commit. The ADAPTER PROOF checks the ruleset translation against that
    positional contract (the manager's physical view is recorded, compared
    only on t0 — it allocates blocks LIFO, not sequentially)."""
    T = int(ids_new.shape[0])
    svc.begin_request(req, T)
    total = past + T
    used = (total + BS - 1) // BS
    virtual_table = list(range(used))
    block_tables = _torch.zeros(1, max(used, 1), dtype=_torch.int32)
    block_tables[0, :used] = _torch.tensor(virtual_table, dtype=_torch.int32)
    kw = dict(
        past_kv_lengths=_torch.tensor([past], dtype=_torch.int32),
        total_kv_lengths=_torch.tensor([total], dtype=_torch.int32),
        input_offsets=_torch.tensor([0, T], dtype=_torch.int32),
        cu_seqlens=_torch.tensor([0, T], dtype=_torch.int32),
        block_tables=block_tables,
        slot_mapping=_torch.arange(past, total, dtype=_torch.int64),
    )
    mgr_ctx = dict(svc.step_ctx)          # the manager's PHYSICAL view
    tok = face.step(input_ids=ids_new,
                    position_ids=_torch.arange(past, total, dtype=_torch.int64),
                    **kw)
    # ---- ADAPTER PROOF: ruleset translation == the positional engine shape
    f_ctx = face.feed.ctx
    exp_slots = [(p // BS, p % BS) for p in range(past, total)]
    proof = {"t0": f_ctx["t0"] == past == mgr_ctx["t0"],
             "slots": f_ctx["slots"] == exp_slots,
             "table": f_ctx["table"] == virtual_table}
    if not all(proof.values()):
        raise AssertionError(
            f"adapter proof FAILED at past={past}: {proof} "
            f"feed={f_ctx} expected_slots={exp_slots[:4]} "
            f"expected_table={virtual_table[:4]}")
    proof_log["steps"] += 1
    if proof_log["steps"] == 1:
        proof_log["physical_vs_virtual_note"] = {
            "mgr_first_slots_head": mgr_ctx["slots"][:2],
            "virtual_first_slots_head": exp_slots[:2],
            "note": "M8 manager allocs physical blocks LIFO (block 127 "
                    "first); the engine contract (tests server / S4 "
                    "forward_raw) is contiguous-sequential — the ruleset "
                    "translates the ENGINE shape; the manager keeps its own "
                    "bookkeeping"}
    svc.commit(req, T)
    return int(tok)


def provider_generate(face, svc, req, prompt_ids, max_new, proof_log):
    svc.register(req)
    past = 0
    toks = []
    nxt = _torch.tensor(prompt_ids, dtype=_torch.int64)
    toks.append(provider_step(face, svc, req, nxt, past, proof_log))
    past += len(prompt_ids)
    for _ in range(max_new - 1):
        if toks[-1] in EOS:
            break
        toks.append(provider_step(face, svc, req,
                                  _torch.tensor([toks[-1]], dtype=_torch.int64),
                                  past, proof_log))
        past += 1
    svc.release(req)
    _torch.cuda.synchronize()
    return toks


# ------------------------------------------------- HF-bound instance helpers
def _to_cuda(model, idx=0):
    """Template modules may default to CPU; move every weight/bias to the
    card BEFORE loading (setattr re-registers through shim __setattr__)."""
    dev = _torch.device(f"cuda:{idx}")
    n = 0
    for name, mod in model.named_modules():
        for leaf in ("weight", "bias"):
            t = getattr(mod, leaf, None)
            if isinstance(t, _torch.Tensor) and t.device != dev:
                setattr(mod, leaf, t.to(dev))
                n += 1
    _torch.cuda.synchronize()
    return n


def _load_hf_bound(model, model_dir):
    """HF checkpoint -> template modules by path (HF-named 1:1; the m8
    loader walk minus its tie_weights call — the template Linear lacks it,
    so the tied lm_head is re-tied here by sharing the loaded embedding).
    Fail-loud on unmapped keys (M14 loader lesson)."""
    import json as _json
    from safetensors import safe_open
    paths = {p: mod for p, mod in model.named_modules() if p}
    idxp = os.path.join(model_dir, "model.safetensors.index.json")
    shards = (sorted(set(_json.load(open(idxp))["weight_map"].values()))
              if os.path.exists(idxp) else ["model.safetensors"])
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    n = 0
    skipped = []
    for shard in shards:
        with safe_open(os.path.join(model_dir, shard), framework="pt",
                       device="cpu") as f:
            for key in f.keys():
                path, _, leaf = key.rpartition(".")
                if path == "lm_head" and tied:
                    continue
                mod = paths.get(path)
                if mod is None or leaf not in getattr(mod, "_parameters", {}):
                    skipped.append(key)
                    continue
                tgt = mod._parameters[leaf]
                val = f.get_tensor(key).to(_torch.device("cuda") if tgt.is_cuda
                                           else _torch.device("cpu"))
                if getattr(mod, "_w_is_wT", False) and leaf == "weight":
                    tgt.copy_(val.t())
                else:
                    tgt.copy_(val)
                n += 1
    if skipped:
        raise RuntimeError(
            f"unmapped checkpoint keys ({len(skipped)}): {sorted(skipped)[:8]}")
    if tied and hasattr(model, "lm_head"):
        model.lm_head.weight = model.model.embed_tokens.weight  # true tying
    _torch.cuda.synchronize()
    return n


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "M8_MODEL", "/private/zenghua/Qwen3-8B"))
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--num-blocks", type=int, default=128)
    ap.add_argument("--il-kernel", action="store_true",
                    help="bind the exposed mha_kvcache op (E2) for decode "
                         "steps; prefill stays on the score-math fallback")
    ap.add_argument("--json-out", default=os.path.join(
        WORKTREE, "artifacts/m15/proto_fiducial.json"))
    args = ap.parse_args()

    res = {"stage": "m15_provider_proto", "model": args.model,
           "tp": 1, "max_new": args.max_new, "instances": {}}
    set_param_dtype(_torch.bfloat16)
    import infinitorch as it
    it.cuda.set_device(m8.DEV_IDX)

    from transformers import AutoTokenizer
    from transformers import Qwen3Config as HFQwen3Config
    tok = AutoTokenizer.from_pretrained(args.model)
    hf_config = HFQwen3Config.from_pretrained(args.model)
    nlayers = hf_config.num_hidden_layers

    # ---- pool FIRST (F-M8-P1-6) — the shim-side IL-layout pool
    t0 = time.time()
    svc = m8.M8PagedKV(None, nlayers)
    svc.bind_shim_pool(args.num_blocks, BS, hf_config.num_key_value_heads,
                       hf_config.head_dim, m8.DEV_IDX)
    log(f"pool bound {args.num_blocks}x{BS} x {nlayers} layers "
        f"({time.time() - t0:.0f}s)")

    # ================ instance V — vLLM-shim via the RULESET ================
    import vllm_compat_il as vc_il
    sys.modules["vllm_compat_v3"] = vc_il           # the harness-side flip
    import vllm_qwen3_model_v3 as vq_il             # binds the RULESET
    t0 = time.time()
    face = vc_il.RulesetProviderFace(
        hf_config, svc, svc.layer_views, max_len=4096, block_size=BS)
    model_v = face.bind_vendored_model()
    n_w = m8.load_model_weights(model_v, args.model)
    _torch.cuda.synchronize()
    if args.il_kernel:
        face.kernels.bind_from_pool(dev_idx=m8.DEV_IDX)
        if os.environ.get("VLLM_COMPAT_IL_REQUIRE_IL_KERNEL") == "1":
            assert face.kernels.decode_available, "E2 bind failed under REQUIRE"
        log("E2 IL kernel BOUND (mha_kvcache via infinicore.ops)")
    res["il_kernel"] = bool(args.il_kernel)
    log(f"instance V (ruleset) built+loaded {time.time() - t0:.0f}s "
        f"({n_w} tensors)")

    proof_log = {"steps": 0, "failures": 0}
    v_reqs = []
    for pi, prompt in enumerate(PROMPTS):
        ids = tok(prompt)["input_ids"]
        t0 = time.time()
        toks = provider_generate(face, svc, f"v-{pi}", ids, args.max_new,
                                 proof_log)
        text = tok.decode([t for t in toks if t not in EOS])
        v_reqs.append({"req": f"v-{pi}", "prompt": prompt,
                       "prompt_tokens": len(ids), "tokens": toks,
                       "gen_tokens": len(toks), "text_head": text[:120],
                       "wall_s": round(time.time() - t0, 1)})
        log(f"V req {pi}: {len(toks)} tok in {v_reqs[-1]['wall_s']}s "
            f"head={text[:60]!r}")
    res["instances"]["V_vllm_shim_ruleset"] = {
        "requests": v_reqs, "adapter_proof": proof_log}
    st = svc.stats()
    assert st["free"] == svc.num_blocks, f"pool not clean after V: {st}"

    # ================ instance H — HF-bound (Gate-A entry) ==================
    # from_modeling_file builds from the checkpoint CONFIG (structure bind
    # only — provenance prov_h); weights are loaded HERE, explicitly, by the
    # HF-name walk (template tree == HF names; m13 never generated, so this
    # path is exercised for the first time in S2).
    from infinitorch.hf.models import qwen3 as hq
    t0 = time.time()
    model_h, prov_h = hq.from_modeling_file(
        "/opt/conda/lib/python3.10/site-packages/transformers/models/"
        "qwen3/modeling_qwen3.py",
        args.model, device="cuda")
    moved = _to_cuda(model_h, m8.DEV_IDX)
    n_h = _load_hf_bound(model_h, args.model)
    _torch.cuda.synchronize()
    log(f"instance H (HF-bound) built {time.time() - t0:.0f}s "
        f"(moved {moved} params to card, loaded {n_h} tensors; plan sha "
        f"{str(prov_h.get('plan_sha256', ''))[:16]})")
    h_reqs = []
    for pi, prompt in enumerate(PROMPTS):
        ids = tok(prompt)["input_ids"]
        t0 = time.time()
        full = model_h.generate(
            _torch.tensor([ids], dtype=_torch.int64).cuda(m8.DEV_IDX),
            max_new_tokens=args.max_new, cache="static")
        gen = full[0][len(ids):].tolist()
        gen = [t for t in gen if t not in EOS]
        text = tok.decode(gen)
        h_reqs.append({"req": f"h-{pi}", "prompt": prompt,
                       "prompt_tokens": len(ids), "tokens": gen,
                       "gen_tokens": len(gen), "text_head": text[:120],
                       "wall_s": round(time.time() - t0, 1)})
        log(f"H req {pi}: {len(gen)} tok in {h_reqs[-1]['wall_s']}s "
            f"head={text[:60]!r}")
    res["instances"]["H_hf_bound"] = {
        "requests": h_reqs,
        "weights_loaded": n_h,
        "provenance": {k: prov_h.get(k) for k in
                       ("plan_file", "plan_sha256")}}

    # ---- V-vs-H delta: RECORDED, not gated (different math paths)
    deltas = []
    for vr, hr in zip(v_reqs, h_reqs):
        n = min(len(vr["tokens"]), len(hr["tokens"]))
        fork = next((i for i in range(n)
                     if vr["tokens"][i] != hr["tokens"][i]), None)
        deltas.append({"req": vr["req"],
                       "v_len": len(vr["tokens"]), "h_len": len(hr["tokens"]),
                       "first_fork_step": fork,
                       "equal_prefix": (fork is None)})
    res["v_h_delta"] = deltas

    # sanity = the France marker: greedy Qwen3 answers " Paris" — garbage
    # (untrained/broken weights) can never pass this
    def france_marker(req):
        head = tok.decode([t for t in req["tokens"][:8] if t not in EOS])
        return "Paris" in head

    sane_v = (all(r["gen_tokens"] >= 8 and r["text_head"] for r in v_reqs)
              and france_marker(v_reqs[0]))
    sane_h = (all(r["gen_tokens"] >= 8 and r["text_head"] for r in h_reqs)
              and france_marker(h_reqs[0]))
    adapter_ok = proof_log["failures"] == 0 and proof_log["steps"] > 0
    res["verdict"] = "PASS" if (sane_v and sane_h and adapter_ok) else "FAIL"
    res["verdict_detail"] = {"sane_v": sane_v, "sane_h": sane_h,
                             "adapter_ok": adapter_ok,
                             "france_marker_v": france_marker(v_reqs[0]),
                             "france_marker_h": france_marker(h_reqs[0])}

    os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
    json.dump(res, open(args.json_out, "w"), indent=1, default=str)
    log(f"saved {args.json_out}")
    log(f"VERDICT: {res['verdict']}  detail={res['verdict_detail']}")
    sys.exit(0 if res["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
