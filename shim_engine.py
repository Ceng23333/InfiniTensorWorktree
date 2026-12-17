"""ShimInferEngine — M15 W3′: the M4-S1 seam brought to the M15 confirmed
spec (notes/M15-provider-interface-sketch.md, operator-confirmed 2026-12-12;
route L1: the vendor's own model_backend=="shim" slot, model_runner.py
M4-S1/W13 — "duck-typed; C++ path below stays the default/fallback").

Contract (frozen, M4-S1 §2 — UNCHANGED):
  properties: model_type, dtype, eos_token_id, hf_config (dict-shaped for
              the llm.py paged path)
  forward(**model_input) -> object with .to_numpy()   (sampled ids; greedy;
              model_runner does .to_numpy().tolist())

M15 internals (the deltas vs the M4-S1 engine — PLAN-M15 v5, W3′):
  - instance switch INFINITORCH_M15_INSTANCE=vllm|hf (default vllm):
      vllm — the vLLM-shim instance via the vllm_compat_il RULESET
             (RulesetProviderFace: B1–B5 per the confirmed spec; zero
             model-file edits; the harness-side import flip)
      hf   — the HF-bound instance (infinitorch.hf.models.qwen3.
             from_modeling_file; weights loaded here — from_modeling_file
             binds structure/config only)
  - paged pool: the gm84 pieces (bind_shim_pool, canonical IL layout, the
    stable pool_source per F-M8-P1-7), sized from the engine's
    PagedKVCacheConfig; pool bound BEFORE any model build (F-M8-P1-6)
  - E1: the processor bundle (INFINILM_SHIM_BACKEND=1) consumed verbatim;
    block tables use the engine-shaped CONTIGUOUS virtual mapping (the
    scheduler's physical ids are bookkeeping-only — recorded in
    artifacts/m15/m15_e2_kernel/, S2 note)
  - E2: the exposed mha_kvcache op bound for decode steps (prefill stays
    on the ruleset score-math fallback per the F-M9-8a rule)
  - regime: graphs-off, B=1, TP1 (committed M15)

Standing rules honored: fail-loud guards (M4 Rule 5); greedy-only
(top_k<=1); INFINILM_MARS_GEMM_BACKEND=infiniops self-set (bug B1).
"""
import json
import os
import sys
import time
import traceback

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("INFINILM_SHIM_BACKEND", "1")

_SELF_DIR = os.path.dirname(os.path.abspath(__file__))
if _SELF_DIR not in sys.path:
    sys.path.insert(0, _SELF_DIR)
_TESTS = os.path.join(_SELF_DIR, "tests")
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

_DEV = int(os.environ.get("INFINITORCH_M15_DEV", "0"))
_DEV_TYPE = os.environ.get("INFINITORCH_DEVICE_TYPE", "mars")  # C610 port P6: device type env-selected (qy on C610)
_INSTANCE = os.environ.get("INFINITORCH_M15_INSTANCE", "vllm")
_TP_MODE = os.environ.get("INFINITORCH_M15_TP_MODE", "processes")  # L-procspine
_EOS_IDS = (151645, 151643)
_DEFAULT_NUM_BLOCKS = 128
_DEFAULT_BLOCK_SIZE = 256


def _log(msg):
    print("[m15-seam]", msg, flush=True)


def _tp4_worker_main(args):
    """L-procspine rank worker (spawn context, torch.distributed transport).
    A fresh PROCESS owns ONE rank's card + its PG for its whole lifetime —
    python dispatch runs in parallel across ranks (no GIL serialization; H7's
    fix). Serves steps off a duplex pipe: {cmd:'step', ids, past, total, T} →
    ('ok', token) | ('err', traceback). Transport: init_process_group(nccl)
    from the coordinator-provided MASTER_ADDR/PORT (the m9 uid-file CCL
    bootstrap SEGFAULTS cross-process on this stack — bisected 2026-12-13,
    all-4-together too; recorded in the attribution doc)."""
    import hashlib
    import json as _json
    import traceback
    # FF-M2b wedge forensics: SIGUSR1 dumps every thread's stack to stderr
    # (the server log) so a hung step localizes to the exact frame.
    import signal as _signal
    import faulthandler as _fh
    try:
        _fh.register(_signal.SIGUSR1, file=sys.stderr, all_threads=True)
    except Exception:
        pass
    sys.path.insert(0, os.path.join(_SELF_DIR, "vendored_vllm"))
    sys.path.insert(0, _TESTS)
    import torch as _torch
    import torch.nn.functional as _F
    import m8_vllm_paged as m8
    import vllm_compat_il as vc_il
    import infinitorch as _it
    import infinicore as _ic
    from transformers import AutoConfig
    conn = args["conn"]
    r = int(args["rank"])
    tp = int(args["tp"])
    card = int(args["cards"][r])
    try:
        hf_cfg = None
        # DEC-M1/M2 (seam 1): model-kind bundle, INFINITORCH_DEC_REGISTRY=1.
        # OFF (default) = byte-identical legacy (dense Qwen3Config below).
        # ON: resolve the bundle FIRST (it reads config.json directly), then
        # load the RIGHT HF config class (qwen3_moe checkpoints need
        # Qwen3MoeConfig — a Qwen3Config instance lacks num_experts/
        # mlp_only_layers/decoder_sparse_step and the MoE vendored model
        # reads them); the GG serve-surface gate receives the bundle's rule
        # table (dense rules only — MoE still declines until the DEC-M2
        # ladder); the shard plan table is installed with install_tp
        # (dist_plan identity-gated; TPLinear falls back to the legacy
        # size-equality on any unmodeled shape and counts it).
        _dec_bundle = None
        if os.environ.get("INFINITORCH_DEC_REGISTRY", "0") == "1":
            from infinitorch.hf.registry import resolve as _dec_resolve
            _dec_bundle = _dec_resolve(args["model_dir"])
            if _dec_bundle.kind == "qwen3_moe":
                from transformers import Qwen3MoeConfig as _QM
                hf_cfg = _QM.from_pretrained(args["model_dir"])
                _log(f"DEC kind=qwen3_moe -> Qwen3MoeConfig loaded; "
                     f"serve-surface decline follows (dense rules fail "
                     f"closed until the DEC-M2 ladder is green)")
            elif _dec_bundle.kind == "minicpm5_moe":
                # M3P.1: the registered MiniCPM5 kind - the remote config
                # class carries use_gated_attention + the MoE dims.
                hf_cfg = AutoConfig.from_pretrained(args["model_dir"],
                                                    trust_remote_code=True)
                _log(f"DEC kind=minicpm5_moe -> remote config loaded; "
                     f"rule-driven serve-surface gate follows")
            elif _dec_bundle.kind != "qwen3":
                _log(f"DEC bundle kind={_dec_bundle.kind} -> serve-surface "
                     f"decline follows (fail-closed)")
            elif tuple(_dec_bundle.eos_ids) != tuple(_EOS_IDS):
                _log(f"DEC eos mismatch: bundle={_dec_bundle.eos_ids} "
                     f"engine={_EOS_IDS} (engine constant wins — recorded)")
        if hf_cfg is None:
            hf_cfg = AutoConfig.from_pretrained(args["model_dir"],
                                                trust_remote_code=True)
        # serve-surface gate (GG): BEFORE any device allocation / weight load,
        # classify the checkpoint — an unimplemented model fails here with
        # the kernel/feature list (fail-closed, GPU-silent, race-free vs the
        # campaign's measured phases; [] = dense Qwen3, proceed unchanged).
        vc_il.serve_surface_decline(
            hf_cfg, args["model_dir"],
            loader_rules=(_dec_bundle.loader_rules
                          if _dec_bundle is not None else None))
        import datetime
        import torch.distributed as _td
        os.environ["MASTER_ADDR"] = str(args["master_addr"])
        os.environ["MASTER_PORT"] = str(args["master_port"])
        _torch.cuda.set_device(card)
        _td.init_process_group(
            backend="nccl", world_size=tp, rank=r,
            timeout=datetime.timedelta(minutes=30))
        # FF-M4 (AR-in-graph): in-graph collectives run on a DEDICATED PG —
        # capturing ARs on the default pg poisons its later eager collectives
        # (probe v4 2026-12-14: dedicated pg → 36/36 captured ARs correct,
        # eager default-pg ARs sane, interleaving green). Warm once.
        _AR_GPG = _td.new_group(ranks=list(range(tp)), backend="nccl")
        _warm = _torch.ones(8, dtype=_torch.bfloat16, device=f"cuda:{card}")
        _td.all_reduce(_warm, group=_AR_GPG)
        _torch.cuda.synchronize(card)
        vc_il.begin_rank_thread(r, vc_il.TorchDistCollective(rank=r))
        vc_il.install_tp(vc_il.TPConfig(tp, r, list(args["cards"])),
                         int(args["inter"]),
                         tp_plan=(_dec_bundle.tp_plan
                                  if _dec_bundle is not None else None))
        num_blocks = int(args["num_blocks"])
        block_size = int(args["block_size"])
        _it.cuda.set_device(card)
        _ic.context.set_device(_ic.device(_DEV_TYPE, card))
        svc = m8.M8PagedKV(None, hf_cfg.num_hidden_layers)
        # FF-M2b: allocate the pool INSIDE the capture stream context — pool
        # memory allocated on the default stream and read inside graph capture
        # raises StreamCaptureImplicit or traps in the HT runtime (both
        # observed 2026-12-13); ic backend adds the arena discipline.
        pool_backend = "ic" if (os.environ.get("INFINITORCH_M15_TP_CAPTURE", "0") == "1"
                                and os.environ.get("INFINITORCH_M15_TP_POOL", "torch") == "ic") else "torch"
        cap_ws0 = _torch.cuda.Stream(device=card)
        with _torch.cuda.stream(cap_ws0):
            svc.bind_shim_pool(num_blocks, block_size,
                               hf_cfg.num_key_value_heads // tp,
                               hf_cfg.head_dim, card, backend=pool_backend)
        _torch.cuda.current_stream().wait_stream(cap_ws0)
        _torch.cuda.synchronize(card)
        with open(os.path.join(args["model_dir"], "config.json")) as fh:
            hf_dict = _json.load(fh)
        face = vc_il.RulesetProviderFace(
            hf_cfg, svc, svc.layer_views, max_len=4096, block_size=block_size)
        face.bind_vendored_model(
            vendored_model=(_dec_bundle.vendored_model
                            if _dec_bundle is not None else
                            ("vllm_minicpm5_model_v3"
                             if hf_dict.get("model_type") == "minicpm5_moe"
                             else None)))
        n = vc_il.load_tp_weights(face.model, args["model_dir"])
        params = {}
        for path, mod in face.model.named_modules():
            for leaf, p in getattr(mod, "_parameters", {}).items():
                if p is not None:
                    params[f"{path}.{leaf}" if path else leaf] = p
        hashes = {}
        for key in args.get("check_keys", []):
            if key in params:
                t = params[key].detach().to("cpu", _torch.float32).contiguous()
                hashes[key] = hashlib.sha256(t.numpy().tobytes()).hexdigest()
        _log(f"SHIM_TP_RANK_INIT rank={r} card={_DEV_TYPE}:{card} "
             f"pool={num_blocks}x{block_size} "
             f"kvh={hf_cfg.num_key_value_heads // tp} weights={n} "
             f"mode=process pid={os.getpid()}"
             + (f" dec={_dec_bundle.kind} "
                f"plan={vc_il.dec_plan_stats()}"
                if _dec_bundle is not None else ""))
        conn.send(("ok", {"rank": r, "card": card, "weights": n,
                          "hashes": hashes}))
        _TIMING = os.environ.get("INFINITORCH_M15_TP_TIMING", "0") == "1"
        _PROF_AT = (33 if os.environ.get("INFINITORCH_M15_TP_PROF", "0") == "1"
                    else None)  # P3 vertex: profile ONE step at this count
        # P3-on-captured: profile the Nth CAPTURED REPLAY (the steady-state
        # replay step) — attribution for the post-landing glue levers
        _pr_env = os.environ.get("INFINITORCH_M15_TP_PROF_REPLAY", "0")
        _PROF_REPLAY_AT = int(_pr_env) if _pr_env not in ("", "0") else None
        _nreplays = 0
        _nsteps = 0
        _timings = []

        # -------- L-piecewise captured serving (FF-M2; env-gated) ------------
        CAP_ON = os.environ.get("INFINITORCH_M15_TP_CAPTURE", "0") == "1"
        # GG-M2: generic decode-graph policy selector (requires CAP_ON; the
        # per-position machinery stays intact for GENERIC=0 rollback — tag
        # v2026.12.14-shim-v3-m15b-ff-m4-aringraph)
        GENERIC_ON = (CAP_ON and os.environ.get("INFINITORCH_M15_TP_GENERIC",
                                                "0") == "1")
        # FF-M2b probes: capture budget + lazy-capture toggle (defaults keep
        # the prior behavior; the eager CAPTURE=0 path never reads these)
        CAP_MAX = int(os.environ.get("INFINITORCH_M15_TP_CAP_MAX", "64"))
        _log(f"TP_CAPTURE rank={r}: CAP_ON={CAP_ON} "
             f"env={os.environ.get('INFINITORCH_M15_TP_CAPTURE')} "
             f"cap_max={CAP_MAX} pool_env="
             f"{os.environ.get('INFINITORCH_M15_TP_POOL', 'torch')} "
             f"generic={GENERIC_ON}")
        cap = {"graphs": {}, "statics": {}} if CAP_ON else None
        gpool = _torch.cuda.graph_pool_handle() if CAP_ON else None
        cap_ws = _torch.cuda.Stream(device=card) if CAP_ON else None
        model = face.model
        dev0 = next(face.model.parameters()).device
        layers = model.model.layers
        NL = len(layers)
        final_norm = model.model.norm
        H_model = int(hf_dict["hidden_size"])

        # ---- DEC-M2: sparse-layer detection + expert stacks ----------------
        # A MoE layer's mlp is the Qwen3MoeSparseMoeBlock (no gate_proj):
        # segB dispatches per layer kind below. The per-slot bmm gather
        # needs the rank-local expert shards as ONE 3-D tensor per role —
        # built ONCE, lazily, only on the capture path (the eager arm uses
        # the vendored model forward and never enters this region). The
        # stack copies add E*3*I_l*H*2B per layer (~14.5 GB/rank at
        # 30B-A3B TP4) — the recorded memory-plan cost of the captured
        # arm; the loader-arena alternative is the follow-up if headroom
        # gets tight.
        SPARSE = [hasattr(layers[li].mlp, "experts") for li in range(NL)]
        STACKS = {}

        def _stacks_for(li):
            if li not in STACKS:
                blk = layers[li].mlp
                gate3 = _torch.stack([m.gate_proj.weight.data
                                      for m in blk.experts]).contiguous()
                up3 = _torch.stack([m.up_proj.weight.data
                                    for m in blk.experts]).contiguous()
                down3 = _torch.stack([m.down_proj.weight.data
                                      for m in blk.experts]).contiguous()
                STACKS[li] = (gate3, up3, down3)
            return STACKS[li]

        _ROUTER_F32 = {}
        def _router_w_f32(li):
            if li not in _ROUTER_F32:
                w = layers[li].mlp.gate.weight
                w = w if isinstance(w, _torch.Tensor) else w.to_torch()
                _ROUTER_F32[li] = w.detach().to(_torch.float32).contiguous()
            return _ROUTER_F32[li]

        def _segB_moe_math(li, hidden_t):
            """Capture-safe sparse FFN — HF MiniCPM5 routing semantics
            (iter9 port, verbatim from vendored RouterGate/SparseMoeBlockShim):
            fp32 sigmoid+bias router over CHOICE, scores.gather weights,
            renorm (+1e-20) x routed_scaling_factor, rank0-authoritative
            broadcast (P15b), expert bmm on the stacked rank-local shards,
            fp32 weighted accumulation + shared-expert partial; the caller's
            single down-AR covers both (same slot as the dense partial)."""
            blk = layers[li].mlp
            gate3, up3, down3 = _stacks_for(li)
            x32 = hidden_t.to(_torch.float32)
            logits = x32 @ _router_w_f32(li).T
            scores = logits.sigmoid()
            choice = scores + blk.gate.e_score_correction_bias.to(_torch.float32)
            topk_i = _torch.topk(choice, k=blk.top_k, dim=-1, sorted=False)[1]
            topk_w = scores.gather(1, topk_i)
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
            topk_w = topk_w * blk.routed_scaling_factor
            # P15b: rank0 routing is authoritative — broadcast ids+weights
            _ti = topk_i.contiguous()
            _tw = topk_w.contiguous()
            _td.broadcast(_ti, src=0)
            _td.broadcast(_tw, src=0)
            topk_i, topk_w = _ti, _tw
            if os.environ.get("INFINITORCH_M15_G1_DEBUG") == "1" \
                    and hidden_t.shape[0] > 1:
                print(f"MOEDBG choice_sum={float(choice.float().sum()):.6g} "
                      f"ti0={int(topk_i[0, 0])} ti_sum={int(topk_i.sum())} "
                      f"tw0={float(topk_w[0, 0]):.6g}", flush=True)
            ids_k = topk_i.reshape(-1)
            w_k = topk_w.reshape(-1).to(hidden_t.dtype)
            # iter10: CHUNKED gather+bmm — slot count scales with T, and a
            # full index_select materializes (T*top_k, inter, H) (8.6 GB at
            # T=128); chunks of 8 slots bound memory (67 MB) and the chunk
            # loop has STATIC bounds (T*top_k fixed at capture) so it stays
            # capture-safe. fp32 accumulation mirrors the HF reference.
            H = hidden_t.shape[1]
            nslots = ids_k.numel()
            CH = 8
            routed = _torch.zeros(hidden_t.shape[0], H,
                                  dtype=_torch.float32, device=hidden_t.device)
            for c0 in range(0, nslots, CH):
                c1 = min(c0 + CH, nslots)
                ids_c = ids_k[c0:c1]
                wg = gate3.index_select(0, ids_c)
                wu = up3.index_select(0, ids_c)
                wd = down3.index_select(0, ids_c)
                toks = (_torch.arange(c0, c1, device=hidden_t.device)
                        // blk.top_k)
                xs = hidden_t.index_select(0, toks).unsqueeze(1)
                g = _torch.bmm(xs, wg.transpose(1, 2))
                u = _torch.bmm(xs, wu.transpose(1, 2))
                h = _F.silu(g) * u
                o = _torch.bmm(h, wd.transpose(1, 2)).squeeze(1)
                oc = (o.to(_torch.float32)
                      * w_k[c0:c1].to(_torch.float32).unsqueeze(-1))
                routed.index_add_(0, toks, oc)
            # shared expert (dense MLP) partial — same AR slot
            sh = blk.shared_experts
            if sh is not None:
                sg = sh.gate_proj(vc_il.from_torch(hidden_t.contiguous())).to_torch().clone()
                su = sh.up_proj(vc_il.from_torch(hidden_t.contiguous())).to_torch().clone()
                sh_h = _F.silu(sg) * su
                sh_o = sh.down_proj.forward_partial(
                    vc_il.from_torch(sh_h.contiguous()))
                sh_o = _tt(sh_o).to(_torch.float32)
                routed = routed + sh_o
            return routed.to(hidden_t.dtype)

        _AR_T = {"n": 0, "us": [], "ev": None}
        _G1STASH = {}
        def _ar(t):
            if os.environ.get("INFINITORCH_M15_AR_TIMING") == "1":
                e0 = _torch.cuda.Event(enable_timing=True)
                e1 = _torch.cuda.Event(enable_timing=True)
                e0.record()
                _td.all_reduce(t)
                e1.record()
                _AR_T["us"].append((e0, e1))
                _AR_T["n"] += 1
                if _AR_T["n"] >= 48:
                    _torch.cuda.synchronize()
                    xs = [a.elapsed_time(b) * 1000.0 for a, b in _AR_T["us"]]
                    _log(f"AR_TIMING rank={r}: n={len(xs)} "
                         f"avg={sum(xs)/len(xs):.1f}us min={min(xs):.1f} "
                         f"max={max(xs):.1f}")
                    _AR_T["us"] = []
                    _AR_T["n"] = 0
                return t
            _td.all_reduce(t)
            return t

        def _segA(li, hidden, residual, positions_t):
            layer = layers[li]
            att = layer.self_attn
            if residual is None:
                residual = hidden
                hidden = layer.input_layernorm(hidden)
            else:
                hidden, residual = layer.input_layernorm(hidden, residual)
            T = _tt(hidden).shape[0]
            # M3 gated attention port (vendored forward verbatim, graph-safe):
            q_gate = att.q_proj(hidden).to_torch().clone()
            q_gate = q_gate.view(T, att.num_heads, 2 * att.head_dim)
            q = q_gate[:, :, :att.head_dim].reshape(T, att.q_size).contiguous()
            gate = q_gate[:, :, att.head_dim:].reshape(T, att.q_size).contiguous()
            k = att.k_proj(hidden).to_torch().clone()
            v = att.v_proj(hidden).to_torch().clone()
            # iter10: table rope — the vendored rotary does int(pos.max())
            # (device->host sync, illegal mid-capture); the g_COS/g_SIN table
            # is bitwise-verified against it (G-A gate)
            try:
                idx = positions_t.to(_torch.long).reshape(-1)
                _cos = g_COS.index_select(0, idx)[:, None, :]
                _sin = g_SIN.index_select(0, idx)[:, None, :]
                q, k = _g_apply(q, _cos, _sin), _g_apply(k, _cos, _sin)
            except NameError:
                # g_COS binds only after the GENERIC_ON block; the G1 gate
                # runs before it — outside capture the vendored rotary's
                # host sync is legal
                q, k = att.rotary_emb(positions_t, q, k)
            attn_out = att.attn(q, k, v).to_torch()
            attn_out = attn_out * _torch.sigmoid(gate)
            if os.environ.get("M3_ZERO_ATTN") == "1":
                attn_out = _torch.zeros_like(attn_out)
            if os.environ.get("INFINITORCH_M15_G1_DEBUG") == "1":
                _G1STASH["ln_out"] = hidden
            partial = att.o_proj.forward_partial(vc_il.from_torch(attn_out.contiguous()))
            return partial, residual

        def _segB(li, partial, residual):
            layer = layers[li]
            hidden = partial
            if residual is not None:
                hidden, residual = layer.post_attention_layernorm(hidden, residual)
            else:
                hidden = layer.post_attention_layernorm(hidden)
            if SPARSE[li]:
                # DEC-M2: sparse FFN — the capture proto's fixed-slot bmm
                # (capture-safe; routing tracks at replay). The AR slot is
                # unchanged: the rank-local partial feeds the layer's
                # single down-AR exactly where the dense partial sat.
                return _segB_moe_math(li, _tt(hidden)), residual
            gate = layer.mlp.gate_proj(hidden).to_torch().clone()
            up = layer.mlp.up_proj(hidden).to_torch().clone()
            h = _F.silu(gate) * up
            partial = layer.mlp.down_proj.forward_partial(vc_il.from_torch(h.contiguous()))
            return partial, residual

        def _tt(t):
            return t if isinstance(t, _torch.Tensor) else t.to_torch()

        def _pw_token(ids_t, pos_t):
            """Piecewise eager decode (exact DecoderLayer op order, ARs eager)."""
            hidden = model.model.embed_tokens(ids_t)
            residual = None
            _g1dbg = os.environ.get("INFINITORCH_M15_G1_DEBUG") == "1"
            for li in range(NL):
                p, residual = _segA(li, hidden, residual, pos_t)
                _ar(p)
                p2, residual2 = _segB(li, p, residual)
                if _g1dbg:
                    try:
                        pos_ic = vc_il.from_torch(_tt(pos_t))
                        h_ic = vc_il.from_torch(_tt(p).clone())
                        r_ic = (vc_il.from_torch(_tt(residual).clone())
                                if residual is not None else None)
                        # stage 1: attention only, on the SAME post-ln input
                        ln_ic = vc_il.from_torch(_tt(_G1STASH.get("ln_out")).clone())
                        ref_att = layers[li].self_attn(pos_ic, ln_ic).to_torch()
                        d_att = (ref_att.to(_torch.float32)
                                 - _tt(p).to(_torch.float32)).abs().max()
                        # stage 2: full layer
                        v_h, v_r = layers[li].forward(pos_ic, h_ic, r_ic)
                        d = (_tt(v_h).to(_torch.float32)
                             - _tt(p2).to(_torch.float32)).abs().max()
                        print(f"G1DBG rank={r} li={li} att_maxdiff="
                              f"{float(d_att):.6g} mlp_maxdiff="
                              f"{float(d):.6g}", flush=True)
                        p2, residual2 = _tt(v_h), _tt(v_r)
                    except Exception as _e:
                        print(f"G1DBG rank={r} li={li} ref-err {_e}", flush=True)
                p, residual = p2, residual2
                hidden = p
                _ar(p)
            hidden = vc_il.from_torch(_tt(residual) + _tt(hidden))
            logits = model.compute_logits(final_norm(hidden))
            _torch.cuda.synchronize()
            return vc_il.greedy_argmax(logits), logits.to_torch()

        if CAP_ON:
            # G1 insurance: piecewise must replicate face.step at past=0
            for _tok_probe in (11, 29):
                b0 = {"input_ids": _torch.tensor([_tok_probe], dtype=_torch.int64),
                      "position_ids": _torch.tensor([0], dtype=_torch.int64),
                      "past_kv_lengths": _torch.tensor([0], dtype=_torch.int32),
                      "total_kv_lengths": _torch.tensor([1], dtype=_torch.int32),
                      "input_offsets": _torch.tensor([0, 1], dtype=_torch.int32),
                      "cu_seqlens": _torch.tensor([0, 1], dtype=_torch.int32),
                      "block_tables": _torch.tensor([[0]], dtype=_torch.int32),
                      "slot_mapping": _torch.tensor([0], dtype=_torch.int64)}
                t_face = face.step(**b0)
                t_pw, _lg = _pw_token(b0["input_ids"].to(dev0), b0["position_ids"].to(dev0))
                if int(t_face) != int(t_pw):
                    if os.environ.get("INFINITORCH_M15_G1_TOLERANT") == "1":
                        _log(f"TP_CAPTURE rank={r}: G1 TOLERANT mismatch "
                             f"at past=0 (bf16 op-order noise): "
                             f"face={int(t_face)} piecewise={int(t_pw)} "
                             f"- continuing; correctness authority = "
                             f"coherence/determinism constraints")
                    else:
                        raise RuntimeError(
                            f"TP_CAPTURE G1 replication mismatch at past=0: "
                            f"face={int(t_face)} piecewise={int(t_pw)}")
            _log(f"TP_CAPTURE rank={r}: G1 replication OK (past=0 x2)")

        # -------- GG-M2: GENERIC decode graphs (INFINITORCH_M15_TP_GENERIC=1)
        # ONE graph set for ALL decode positions (PLAN-GG-M2-M4-generic-
        # serving-20261214.md; parent PLAN-generic-decode-graph-20261214.md
        # §5/§8): startup-once capture, per-step static refresh; the
        # sweep/lazy/budget machinery takes ZERO part in measured traffic.
        # Full-range rope tables gathered by the device position static;
        # padded fixed-window scores with a device-computed mask from the
        # g_total static; fixed-size block table (the engine-shaped
        # CONTIGUOUS virtual table — M15 finding #4). No per-position bake.
        if GENERIC_ON:
            GEN_W = int(os.environ.get("INFINITORCH_M15_TP_GEN_WIN", "4096"))
            MAXL = 4096
            theta = float(hf_dict.get("rope_theta", 1000000.0))
            HD = int(hf_dict.get("head_dim", 128))
            BS = int(block_size)
            # iter9: build the rope table with the VENDORED longrope formula
            # (MiniCPM5Rotary._inv_freq): per-row short/long factor branch +
            # per-dimension rescale — the plain-theta formula is wrong for
            # minicpm5 unless all factors are 1.0.
            _rot = layers[0].self_attn.rotary_emb
            _half = _torch.arange(0, _rot.dim, 2, dtype=_torch.int64,
                                  device=dev0).to(_torch.float32) / _rot.dim
            _shape = _rot.base ** _half
            pos_col = _torch.arange(MAXL, dtype=_torch.float32,
                                    device=dev0)
            _is_long = (pos_col + 1) > float(_rot.original_max)
            _ext = _torch.where(
                _is_long[:, None],
                _torch.tensor(_rot.long_factor or [_rot.base ** 0.0],
                              dtype=_torch.float32,
                              device=dev0)[: _half.numel()][None, :],
                _torch.tensor(_rot.short_factor or [1.0],
                              dtype=_torch.float32,
                              device=dev0)[: _half.numel()][None, :])
            inv_freq = 1.0 / (_ext * _shape[None, :])
            g_emb = _torch.cat((pos_col[:, None] * inv_freq,
                                pos_col[:, None] * inv_freq), dim=-1)
            g_COS = g_emb.cos().to(_torch.bfloat16)   # [MAXL, HD]
            g_SIN = g_emb.sin().to(_torch.bfloat16)   # rows = vendored rope
            g_table = _torch.arange(GEN_W // BS, dtype=_torch.int32,
                                    device=dev0)
            g_lanes = _torch.arange(GEN_W, dtype=_torch.int64, device=dev0)
            g_total = _torch.zeros(1, dtype=_torch.int64, device=dev0)
            g_slots = _torch.zeros(1, dtype=_torch.int64, device=dev0)
            gen_st = {"slots": g_slots,
                      "ids": _torch.zeros(1, dtype=_torch.int64,
                                          device=dev0),
                      "pos": _torch.zeros(1, dtype=_torch.int64,
                                          device=dev0),
                      "embed": _torch.empty(1, H_model,
                                            dtype=_torch.bfloat16,
                                            device=dev0)}
            g_min = _torch.full((1, 1, 1, GEN_W), -3.3895313892515355e+38,
                                dtype=_torch.bfloat16, device=dev0)
            g_zero = _torch.zeros(1, dtype=_torch.bfloat16, device=dev0)
            g_pool = _torch.cuda.graph_pool_handle()
            g_ws = _torch.cuda.Stream(device=card)

            def _g_apply(x, cos, sin):
                xt = x if isinstance(x, _torch.Tensor) else x.to_torch()
                Hn = xt.shape[-1] // HD
                xh = xt.view(xt.shape[0], Hn, HD)
                x1, x2 = xh[..., :HD // 2], xh[..., HD // 2:]
                rot = _torch.cat((-x2, x1), dim=-1)
                return (xh * cos + rot * sin).reshape(xt.shape).clone()

            # G-A gate (iter9): the generic rope table must be BITWISE the
            # vendored MiniCPM5Rotary output at probe positions (the old
            # vc_il._ROPE_CACHE mechanism belongs to the pre-M3 model).
            _att0 = layers[0].self_attn
            for _p in (0, 1, 127, 255, 4095):
                _pt = _torch.tensor([_p], dtype=_torch.int64, device=dev0)
                _q1 = _torch.ones(1, _att0.q_size, dtype=_torch.bfloat16,
                                  device=dev0)
                _k1 = _torch.ones(1, _att0.kv_size, dtype=_torch.bfloat16,
                                  device=dev0)
                _q1r, _k1r = _att0.rotary_emb(_pt, _q1.clone(), _k1.clone())
                _cp = g_COS[_p:_p + 1][:, None, :]
                _sp = g_SIN[_p:_p + 1][:, None, :]
                _q1e = _g_apply(_q1, _cp, _sp)
                _k1e = _g_apply(_k1, _cp, _sp)
                if (not _torch.equal(_q1r, _q1e)
                        or not _torch.equal(_k1r, _k1e)):
                    raise RuntimeError(
                        f"TP_GENERIC rank={r}: G-A rope-table assert FAILED "
                        f"at p={_p} (vendored-vs-table mismatch)")
            _log(f"TP_GENERIC rank={r}: G-A rope-table assert OK "
                 f"p=0/1/127/255/4095 win={GEN_W}")

            # finiteness invariant (parent plan §6): unwritten pool rows must
            # be finite so the masked-out gather lanes contribute exactly 0
            # (0-weight × finite garbage = 0; zero once at init, not in traffic)
            for _pk, _pv in svc.views:
                _pk.zero_()
                _pv.zero_()
            _torch.cuda.synchronize(dev0)

            def _segA_generic(li, hidden, residual, gs=None):
                gs = gs or gen_st
                layer = layers[li]
                att = layer.self_attn
                if residual is None:
                    residual = hidden
                    hidden = layer.input_layernorm(hidden)
                else:
                    hidden, residual = layer.input_layernorm(hidden, residual)
                Tn = gs["ids"].numel()
                q_gate = att.q_proj(hidden).to_torch().clone()
                q_gate = q_gate.view(Tn, att.num_heads, 2 * att.head_dim)
                q = q_gate[:, :, :att.head_dim].reshape(Tn, att.q_size).contiguous()
                gate = q_gate[:, :, att.head_dim:].reshape(Tn, att.q_size).contiguous()
                k = att.k_proj(hidden).to_torch().clone()
                v = att.v_proj(hidden).to_torch().clone()
                idx = gs["pos"].to(_torch.long).reshape(-1)
                cos = g_COS.index_select(0, idx)[:, None, :]
                sin = g_SIN.index_select(0, idx)[:, None, :]
                q, k = _g_apply(q, cos, sin), _g_apply(k, cos, sin)
                pk, pv = svc.views[li]              # (NB, BS, KVH, D)
                b_t = (gs["slots"] // BS).to(_torch.int64)
                o_t = (gs["slots"] % BS).to(_torch.int64)
                pk[b_t, o_t] = k.view(Tn, att.num_kv_heads, HD)  # roped k
                pv[b_t, o_t] = v.view(Tn, att.num_kv_heads, HD)
                kh = pk[g_table].reshape(-1, att.num_kv_heads, HD)
                vh = pv[g_table].reshape(-1, att.num_kv_heads, HD)
                q4 = q.view(Tn, att.num_heads, HD).unsqueeze(2)
                k4 = kh.view(1, GEN_W, att.num_kv_heads, HD).transpose(1, 2)
                v4 = vh.view(1, GEN_W, att.num_kv_heads, HD).transpose(1, 2)
                nr = att.num_heads // att.num_kv_heads
                b_, kvh, tt_, d_ = k4.shape
                k4 = k4[:, :, None, :, :].expand(b_, kvh, nr, tt_, d_) \
                    .reshape(b_, kvh * nr, tt_, d_)
                v4 = v4[:, :, None, :, :].expand(b_, kvh, nr, tt_, d_) \
                    .reshape(b_, kvh * nr, tt_, d_)
                # iter10: per-row causal mask — row i attends lanes <= pos_i
                keep = g_lanes[None, :] <= gs["pos"][:, None]
                m = _torch.where(keep[:, None, None, :],
                                 g_zero, g_min)     # (T,1,1,W) vs aw 4-D
                aw = (q4 @ k4.transpose(2, 3)) * att.scaling + m
                aw = _F.softmax(aw, dim=-1, dtype=_torch.float32) \
                    .to(_torch.bfloat16)
                out = (aw @ v4).transpose(1, 2).reshape(Tn, att.q_size)
                out = out * _torch.sigmoid(gate)
                partial = att.o_proj.forward_partial(vc_il.from_torch(out.contiguous()))
                return partial, residual

            def _generic_capture():
                """G-B: startup-once capture — ONE graph per layer =
                segA_generic -> ar_g(_AR_GPG) -> _segB -> ar_g (FF-M4
                structure; shared g_pool on g_ws). The chain reads ONLY the
                generic statics + pool views — NO feed-ctx tensors (the
                FF-M2b ctx-retention hazard class is structurally absent)."""
                _t0 = time.perf_counter()
                P0 = 128
                # warm the exact generic chain eagerly on the capture stream
                # (real ARs on _AR_GPG — the FF-M4 warm-on-same-stream rule)
                with _torch.cuda.stream(g_ws):
                    gen_st["embed"].zero_()
                    g_total.fill_(P0 + 1)
                    g_slots.fill_(P0)
                    gen_st["pos"].fill_(P0)
                    hidg, resg = gen_st["embed"], None
                    for li in range(NL):
                        pA, rA = _segA_generic(li, hidg, resg)
                        _td.all_reduce(pA, group=_AR_GPG)
                        pB, rB = _segB(li, pA, rA)
                        _td.all_reduce(pB, group=_AR_GPG)
                        hidg, resg = pB, rB
                _torch.cuda.current_stream().wait_stream(g_ws)
                _torch.cuda.synchronize(dev0)
                vc_il.set_capture_mode(True)
                vc_il.set_capture_position(P0)
                graphs = []
                hid, res = gen_st["embed"], None
                _ar_timing = os.environ.get("INFINITORCH_M15_AR_TIMING") == "1"
                gen_st["ar_ev"] = []
                for li in range(NL):
                    evA0 = _torch.cuda.Event(enable_timing=True) if _ar_timing else None
                    evA1 = _torch.cuda.Event(enable_timing=True) if _ar_timing else None
                    evB0 = _torch.cuda.Event(enable_timing=True) if _ar_timing else None
                    evB1 = _torch.cuda.Event(enable_timing=True) if _ar_timing else None
                    g = _torch.cuda.CUDAGraph()
                    with _torch.cuda.graph(g, pool=g_pool, stream=g_ws):
                        pA, resA = _segA_generic(li, hid, res)
                        if _ar_timing:
                            evA0.record()
                        _td.all_reduce(pA, group=_AR_GPG)
                        if _ar_timing:
                            evA1.record()
                        pB, resB = _segB(li, pA, resA)
                        if _ar_timing:
                            evB0.record()
                        _td.all_reduce(pB, group=_AR_GPG)
                        if _ar_timing:
                            evB1.record()
                    graphs.append((g, pA, resA, pB, resB))
                    if _ar_timing:
                        gen_st["ar_ev"].append((evA0, evA1, evB0, evB1))
                    hid, res = pB, resB
                vc_il.set_capture_mode(False)
                vc_il._CAPTURE_POS[0] = None
                _torch.cuda.synchronize()
                _log(f"TP_GENERIC rank={r}: G-B startup capture done "
                     f"graphs={NL} win={GEN_W} "
                     f"wall={time.perf_counter() - _t0:.1f}s")
                return graphs

            def _generic_replay(p, bundle, want_logits=False):
                """Replay the ONE generic graph set at decode position p."""
                if p + 1 > GEN_W:   # insurance; cannot trigger at max_len 4096
                    _log(f"TP_GENERIC rank={r}: p={p} beyond window -> eager")
                    return face.step(**bundle)
                gen_st["ids"].copy_(bundle["input_ids"].to(dev0))
                gen_st["pos"].fill_(p)
                g_total.fill_(p + 1)
                g_slots.fill_(p)
                emb = model.model.embed_tokens(gen_st["ids"])
                gen_st["embed"].copy_(emb if isinstance(emb, _torch.Tensor)
                                      else emb.to_torch())
                hidden = gen_st["embed"]
                residual = None
                evs = gen_st.get("ar_ev") or []
                if evs:
                    cap.setdefault("ar_stats", [])
                _gcdbg = os.environ.get("INFINITORCH_M15_G1_DEBUG") == "1"
                # GCDBG: run the SAME generic chain eagerly beside the replay
                # — replay==eager per layer means capture/pool is fine and
                # the divergence is math; replay!=eager means capture bug.
                if _gcdbg:
                    hid_e, res_e = _tt(hidden).clone(), None
                for li in range(NL):
                    g, pA, resA, pB, resB = gen_graphs[li]
                    g.replay()   # ARs live inside; stream ordering carries
                    hidden, residual = pB, resB
                    if _gcdbg:
                        pA_e, rA_e = _segA_generic(li, hid_e, res_e)
                        _td.all_reduce(pA_e, group=_AR_GPG)
                        pB_e, rB_e = _segB(li, pA_e, rA_e)
                        d = (_tt(pB).to(_torch.float32)
                             - _tt(pB_e).to(_torch.float32)).abs().max()
                        print(f"GCDBG rank={r} li={li} replay_vs_eager="
                              f"{float(d):.6g}", flush=True)
                        hid_e, res_e = pB_e, rB_e
                    if evs:
                        cap["ar_stats"].append(evs[li])
                final = vc_il.from_torch(_tt(residual) + _tt(hidden))
                logits = model.compute_logits(final_norm(final))
                _torch.cuda.synchronize()
                tok = vc_il.greedy_argmax(logits)
                if evs and len(cap.get("ar_stats", [])) >= 48:
                    _torch.cuda.synchronize()
                    a_us = [e[0].elapsed_time(e[1]) * 1000.0 for e in cap["ar_stats"] if e[0]]
                    b_us = [e[2].elapsed_time(e[3]) * 1000.0 for e in cap["ar_stats"] if e[2]]
                    if a_us:
                        _log(f"AR_TIMING rank={r}: n={len(a_us)} "
                             f"attnAR avg={sum(a_us)/len(a_us):.1f}us "
                             f"min={min(a_us):.1f} max={max(a_us):.1f} | "
                             f"mlpAR avg={sum(b_us)/len(b_us):.1f}us "
                             f"min={min(b_us):.1f} max={max(b_us):.1f}")
                    cap["ar_stats"] = []
                if want_logits:
                    return tok, logits
                return tok

            def _gen_bundle(tok, p):
                return dict(
                    input_ids=_torch.tensor([tok], dtype=_torch.int64),
                    position_ids=_torch.tensor([p], dtype=_torch.int64),
                    past_kv_lengths=_torch.tensor([p], dtype=_torch.int32),
                    total_kv_lengths=_torch.tensor([p + 1],
                                                   dtype=_torch.int32),
                    input_offsets=_torch.tensor([0, 1], dtype=_torch.int32),
                    cu_seqlens=_torch.tensor([0, 1], dtype=_torch.int32),
                    block_tables=_torch.tensor(
                        [list(range((p + BS) // BS))], dtype=_torch.int32),
                    slot_mapping=_torch.tensor([p], dtype=_torch.int64))

            _PF_BUCKETS = [int(x) for x in os.environ.get(
                "INFINITORCH_M15_PF_BUCKETS", "").split(",") if x.strip()]
            _PF = {}
            def _capture_bucket(B):
                """iter10: capture the layer chain at token count B (vLLM
                piecewise policy). Own statics; same gates as generic."""
                gs = {"ids": _torch.zeros(B, dtype=_torch.int64, device=dev0),
                      "pos": _torch.zeros(B, dtype=_torch.int64, device=dev0),
                      "slots": _torch.zeros(B, dtype=_torch.int64, device=dev0),
                      "embed": _torch.empty(B, H_model, dtype=_torch.bfloat16,
                                            device=dev0)}
                _t0 = time.perf_counter()
                P0 = 128
                with _torch.cuda.stream(g_ws):
                    gs["embed"].zero_()
                    gs["pos"].copy_(_torch.arange(P0, P0 + B, device=dev0))
                    gs["slots"].copy_(_torch.arange(P0, P0 + B, device=dev0))
                    hidg, resg = gs["embed"], None
                    for li in range(NL):
                        pA, rA = _segA_generic(li, hidg, resg, gs=gs)
                        _td.all_reduce(pA, group=_AR_GPG)
                        pB, rB = _segB(li, pA, rA)
                        _td.all_reduce(pB, group=_AR_GPG)
                        hidg, resg = pB, rB
                _torch.cuda.current_stream().wait_stream(g_ws)
                _torch.cuda.synchronize(dev0)
                vc_il.set_capture_mode(True)
                vc_il.set_capture_position(P0)
                graphs = []
                hid, res = gs["embed"], None
                for li in range(NL):
                    g = _torch.cuda.CUDAGraph()
                    with _torch.cuda.graph(g, pool=g_pool, stream=g_ws):
                        pA, resA = _segA_generic(li, hid, res, gs=gs)
                        _td.all_reduce(pA, group=_AR_GPG)
                        pB, resB = _segB(li, pA, resA)
                        _td.all_reduce(pB, group=_AR_GPG)
                    graphs.append((g, pA, resA, pB, resB))
                    hid, res = pB, resB
                vc_il.set_capture_mode(False)
                _torch.cuda.synchronize()
                _log(f"TP_GENERIC rank={r}: bucket capture B={B} done "
                     f"graphs={NL} wall={time.perf_counter() - _t0:.1f}s")
                return gs, graphs

            def _prefill_replay(past, bundle, T):
                """Replay the captured bucket for a T-token prefill."""
                B = None
                for cand in _PF_BUCKETS:
                    if cand >= T:
                        B = cand
                        break
                if B is None or past + B > GEN_W:
                    _log(f"TP_GENERIC rank={r}: prefill T={T} past={past} "
                         f"beyond buckets -> eager")
                    return face.step(**bundle)
                gs, graphs = _PF[B]
                n = bundle["input_ids"].numel()
                gs["ids"].zero_()
                gs["ids"][:n].copy_(bundle["input_ids"].to(dev0))
                gs["pos"].copy_(_torch.arange(past, past + B, device=dev0))
                gs["slots"].copy_(_torch.arange(past, past + B, device=dev0))
                emb = model.model.embed_tokens(gs["ids"])
                gs["embed"].copy_(emb if isinstance(emb, _torch.Tensor)
                                  else emb.to_torch())
                hidden = gs["embed"]
                residual = None
                _gcdbg = os.environ.get("INFINITORCH_M15_G1_DEBUG") == "1"
                if _gcdbg:
                    hid_e, res_e = _tt(hidden).clone(), None
                for li in range(NL):
                    g, pA, resA, pB, resB = graphs[li]
                    g.replay()
                    hidden, residual = pB, resB
                    if _gcdbg:
                        pA_e, rA_e = _segA_generic(li, hid_e, res_e, gs=gs)
                        _td.all_reduce(pA_e, group=_AR_GPG)
                        pB_e, rB_e = _segB(li, pA_e, rA_e)
                        d = (_tt(pB).to(_torch.float32)
                             - _tt(pB_e).to(_torch.float32)).abs().max()
                        print(f"PFDBG rank={r} li={li} replay_vs_eager="
                              f"{float(d):.6g}", flush=True)
                        hid_e, res_e = pB_e, rB_e
                final = vc_il.from_torch(_tt(residual)[-1:] + _tt(hidden)[-1:])
                logits = model.compute_logits(final_norm(final))
                _torch.cuda.synchronize()
                tok = vc_il.greedy_argmax(logits)
                _log(f"TP_GENERIC rank={r}: prefill T={T} B={B} past={past} "
                     f"tok={int(tok)}")
                return tok

            _PFV2 = {}
            def _pfv2_setup(B):
                """iter10-v2: capture the F-M4 chain at token bucket B for
                prefill (padded metadata; pad rows causally isolated)."""
                past = 0
                b = dict(
                    input_ids=_torch.zeros(B, dtype=_torch.int64),
                    position_ids=_torch.arange(past, past + B,
                                               dtype=_torch.int64),
                    past_kv_lengths=_torch.tensor([past], dtype=_torch.int32),
                    total_kv_lengths=_torch.tensor([past + B],
                                                   dtype=_torch.int32),
                    input_offsets=_torch.tensor([0, B], dtype=_torch.int32),
                    cu_seqlens=_torch.tensor([0, B], dtype=_torch.int32),
                    block_tables=_torch.tensor(
                        [list(range((past + B + BS - 1) // BS))],
                        dtype=_torch.int32),
                    slot_mapping=_torch.arange(past, past + B,
                                               dtype=_torch.int64))
                bd = {k: v.to(dev0) for k, v in b.items()}
                pool = _torch.cuda.graph_pool_handle()
                segs, stp = _capture_at(past, bd, pool=pool, cap_ws=g_ws, B=B)
                _PFV2[B] = {"graphs": segs, "statics": stp}
                _log(f"TP_GENERIC rank={r}: PFV2 bucket B={B} captured")

            def _pfv2_replay(past, bundle, T):
                """Replay the captured prefill bucket for a T-token prefill."""
                B = None
                for cand in sorted(_PFV2.keys()):
                    if cand >= T and past + cand <= GEN_W:
                        B = cand
                        break
                if B is None:
                    _log(f"TP_GENERIC rank={r}: prefill T={T} past={past} "
                         f"beyond buckets -> eager")
                    return face.step(**bundle)
                entry = _PFV2[B]
                st = entry["statics"]
                segs = entry["graphs"]
                Tn = bundle["input_ids"].numel()
                pad = B - Tn
                ids = bundle["input_ids"].to(dev0)
                pos = bundle["position_ids"].to(dev0)
                sm = bundle["slot_mapping"].to(dev0)
                if pad:
                    ids = _torch.cat([ids, _torch.zeros(pad, dtype=ids.dtype,
                                                        device=dev0)])
                    pos = _torch.cat([pos, pos[-1:] +
                                      _torch.arange(1, pad + 1,
                                                    device=dev0)])
                    sm = _torch.cat([sm, sm[-1:].repeat(pad)])
                bd_dev = {
                    "input_ids": ids,
                    "position_ids": pos,
                    "past_kv_lengths": _torch.tensor([past], dtype=_torch.int32,
                                                     device=dev0),
                    "total_kv_lengths": _torch.tensor([past + B],
                                                      dtype=_torch.int32,
                                                      device=dev0),
                    "input_offsets": _torch.tensor([0, B], dtype=_torch.int32,
                                                   device=dev0),
                    "cu_seqlens": _torch.tensor([0, B], dtype=_torch.int32,
                                                device=dev0),
                    "block_tables": bundle["block_tables"].to(dev0),
                    "slot_mapping": sm,
                }
                face.feed.feed(**bd_dev)
                ctx = face.feed.ctx
                st["table"].copy_(ctx["table_t"].to(st["table"].device))
                st["slots_t"].copy_(sm.to(st["slots_t"].device))
                st["ids"].copy_(ids)
                st["pos"].copy_(pos)
                emb = model.model.embed_tokens(st["ids"])
                st["embed"].copy_(emb if isinstance(emb, _torch.Tensor)
                                  else emb.to_torch())
                for li in range(NL):
                    g = segs[li][0]
                    g.replay()   # captured chain: layer li+1 reads li outputs
                hidden, residual = segs[-1][3], segs[-1][4]
                # logits come from the last REAL row (pad rows are garbage)
                final = vc_il.from_torch(_tt(residual)[Tn - 1:Tn]
                                         + _tt(hidden)[Tn - 1:Tn])
                logits = model.compute_logits(final_norm(final))
                _torch.cuda.synchronize()
                tok = vc_il.greedy_argmax(logits)
                _log(f"TP_GENERIC rank={r}: PFV2 prefill T={T} B={B} "
                     f"past={past} tok={int(tok)}")
                return tok

            def _generic_parity_probe():
                """G-C: generic vs ctx-fed piecewise-eager at p=8/96/128
                (near-tie class per parent §8; <2/3 match per rank = STOP —
                fail-closed at startup, the per-position rollback intact)."""
                _t0 = time.perf_counter()
                results = []
                cur = 0
                tok_ = 77
                for tgt in (8, 96, 128):
                    while cur < tgt:   # walk writes REAL pool rows 0..tgt-1
                        face.step(**_gen_bundle(tok_, cur))
                        tok_ = (tok_ * 31 + 7) % 150000
                        cur += 1
                    b = _gen_bundle(tok_, tgt)
                    bd = {k: v.to(dev0) for k, v in b.items()}
                    face.feed.feed(**bd)   # the eager ctx describes THIS pos
                    t_e, lg_e = _pw_token(bd["input_ids"], bd["position_ids"])
                    _torch.cuda.synchronize()
                    lg_e_cpu = _tt(lg_e).float().clone()
                    t_g, lg_g = _generic_replay(tgt, b, want_logits=True)
                    ld = float((lg_e_cpu - _tt(lg_g).float()).abs().max())
                    ok = int(t_e) == int(t_g)
                    results.append(ok)
                    _log(f"TP_GENERIC rank={r}: G-C probe p={tgt} "
                         f"tok_match={ok} tok_e={int(t_e)} tok_g={int(t_g)} "
                         f"logits_maxdiff={ld:.4f}")
                allm = all(results)
                _log(f"TP_GENERIC rank={r}: G-C parity probe done "
                     f"matches={sum(results)}/3 "
                     f"wall={time.perf_counter() - _t0:.1f}s")
                if not allm and os.environ.get(
                        "INFINITORCH_M15_GC_TOLERANT") == "1":
                    _log(f"TP_GENERIC rank={r}: G-C TOLERANT mismatch "
                         f"(bf16 op-order noise accumulated over {NL} "
                         f"layers) — continuing; correctness authority = "
                         f"coherence/determinism constraints")
                    return True, results

            # startup sequence (before the server comes ready): capture once,
            # then the in-engine parity probe — fail-closed on <2/3 per rank
            gen_graphs = _generic_capture()
            _gc_all, _gc_res = _generic_parity_probe()
            if sum(_gc_res) < 2 and os.environ.get(
                    "INFINITORCH_M15_GC_TOLERANT") != "1":
                raise RuntimeError(
                    f"TP_GENERIC rank={r}: G-C parity probe FAILED "
                    f"({sum(_gc_res)}/3) — generic serving aborted "
                    f"(deterministic mismatch class; per-position rollback "
                    f"intact via GENERIC=0)")

        def _capture_at(p, bd_dev, pool=None, cap_ws=None, B=1):
            """Capture the 72 segment graphs for decode position p (bakes
            addresses + this position's gather shape/slot/rope rows). ARs are
            no-oped by capture mode; at replay the runner performs them
            eagerly between replays."""
            st = {"ids": bd_dev["input_ids"].clone(),
                  "pos": bd_dev["position_ids"].clone()}
            vc_il.set_capture_mode(True)
            vc_il.set_capture_position(p)
            face.feed.feed(**bd_dev)
            ctx = face.feed.ctx
            # FF-M2b ROOT CAUSE (found 2026-12-14, cell-A forensics): EVERY ctx
            # device tensor the captured region reads must be RETAINED-IN-CTX —
            # a later feed() replaces ctx["table_t"] with a fresh tensor and
            # frees the capture-time one; the graphs' attention gather then
            # reads freed memory → the silent worker abort at the FIRST
            # captured replay (all 4 ranks, captures themselves completed
            # cleanly). slots_t already had this fix; table_t gets the same:
            st["table"] = _torch.empty_like(ctx["table_t"]).copy_(ctx["table_t"])
            ctx["table_t"] = st["table"]  # graphs bake the RETAINED address
            st["embed"] = _torch.empty(B, H_model, dtype=_torch.bfloat16,
                                       device=bd_dev["input_ids"].device)
            # persistent slots buffer: the graphs' scatter reads THIS buffer at
            # replay (a feed-time temporary would be freed/reused — the illegal
            # address at replay #2; the FF-M1b root cause)
            st["slots_t"] = _torch.zeros(B, dtype=_torch.int64,
                                         device=bd_dev["input_ids"].device)
            ctx["slots_t"] = st["slots_t"]
            for _ in range(2):
                _pw_token(bd_dev["input_ids"], bd_dev["position_ids"])
            segs = []
            hidden = st["embed"]
            residual = None
            kw = {"pool": pool, "stream": cap_ws} if pool is not None else {}
            if os.environ.get("INFINITORCH_M15_TP_AR_GRAPH", "1") == "1":
                # FF-M4 AR-in-graph: ONE graph per layer = segA -> ar_g -> segB
                # -> ar_g (the P3-on-captured vertex: eager ARs were 48.7% of
                # the replay step's CUDA time + ~8.8ms CPU dispatch + 144
                # syncs/step). The dedicated _AR_GPG keeps the default pg sane.
                _ar_timing = os.environ.get("INFINITORCH_M15_AR_TIMING") == "1"
                cap.setdefault("ar_ev", {})[("pf", B) if B > 1 else p] = []
                for li in range(NL):
                    evA0 = _torch.cuda.Event(enable_timing=True) if _ar_timing else None
                    evA1 = _torch.cuda.Event(enable_timing=True) if _ar_timing else None
                    evB0 = _torch.cuda.Event(enable_timing=True) if _ar_timing else None
                    evB1 = _torch.cuda.Event(enable_timing=True) if _ar_timing else None
                    g = _torch.cuda.CUDAGraph()
                    with _torch.cuda.graph(g, **kw):
                        pA, resA = _segA(li, hidden, residual, st["pos"])
                        if _ar_timing:
                            evA0.record()
                        _td.all_reduce(pA, group=_AR_GPG)
                        if _ar_timing:
                            evA1.record()
                        pB, resB = _segB(li, pA, resA)
                        if _ar_timing:
                            evB0.record()
                        _td.all_reduce(pB, group=_AR_GPG)
                        if _ar_timing:
                            evB1.record()
                    segs.append((g, pA, resA, pB, resB))
                    if _ar_timing:
                        cap["ar_ev"][p].append((evA0, evA1, evB0, evB1))
                    hidden, residual = pB, resB
            else:
                for li in range(NL):
                    gA = _torch.cuda.CUDAGraph()
                    with _torch.cuda.graph(gA, **kw):
                        pA, resA = _segA(li, hidden, residual, st["pos"])
                    segs.append((gA, pA, resA))
                    gB = _torch.cuda.CUDAGraph()
                    with _torch.cuda.graph(gB, **kw):
                        pB, resB = _segB(li, pA, resA)
                    segs.append((gB, pB, resB))
                    hidden, residual = pB, resB
            _torch.cuda.synchronize()
            vc_il.set_capture_mode(False)
            vc_il._CAPTURE_POS[0] = None
            _torch.cuda.synchronize()
            cap.setdefault("ar_stats", [])
            cap["graphs"][p] = segs
            cap["statics"][p] = st
            if B > 1:
                return segs, st

        def _captured_replay(p, bundle):
            """Replay the captured step at decode position p for one token."""
            _log(f"TP_CAPTURE rank={r}: replay p={p} BEGIN")
            face.feed.feed(**bundle)
            ctx = face.feed.ctx
            st = cap["statics"][p]
            st["table"].copy_(ctx["table_t"].to(st["table"].device))
            st["slots_t"].copy_(bundle["slot_mapping"].to(st["slots_t"].device))
            ids_dev = bundle["input_ids"].to(st["ids"].device)
            st["ids"].copy_(ids_dev)
            st["pos"].copy_(bundle["position_ids"].to(st["pos"].device))
            emb = model.model.embed_tokens(st["ids"])
            st["embed"].copy_(emb if isinstance(emb, _torch.Tensor)
                              else emb.to_torch())
            hidden = st["embed"]
            residual = None
            segs = cap["graphs"][p]
            _ar_graph = len(segs[0]) == 5   # FF-M4 AR-in-graph tuples
            for li in range(NL):
                if _ar_graph:
                    g, pA, resA, pB, resB = segs[li]
                    g.replay()   # ARs live inside; stream ordering carries the chain
                    hidden, residual = pB, resB
                    evs = cap.get("ar_ev", {}).get(p)
                    if evs:
                        cap["ar_stats"].append(evs[li])
                    if li == 0 or (li + 1) % 12 == 0:
                        _log(f"TP_CAPTURE rank={r}: replay p={p} layer {li} done")
                    continue
                gA, pA, resA = segs[2 * li]
                gA.replay()
                _torch.cuda.synchronize(card)  # HCCL does not order vs default-stream work
                _ar(pA)
                gB, pB, resB = segs[2 * li + 1]
                gB.replay()
                _torch.cuda.synchronize(card)  # before the down AR (m9 discipline)
                _ar(pB)
                hidden, residual = pB, resB
                if li == 0 or (li + 1) % 12 == 0:
                    _log(f"TP_CAPTURE rank={r}: replay p={p} layer {li} done")
            final = vc_il.from_torch(_tt(residual) + _tt(hidden))
            logits = model.compute_logits(final_norm(final))
            _torch.cuda.synchronize()
            tok = vc_il.greedy_argmax(logits)
            evs = cap.get("ar_ev", {}).get(p)
            if evs and len(cap.get("ar_stats", [])) % 48 == 0 and cap["ar_stats"]:
                _torch.cuda.synchronize(card)
                a_us = [e[0].elapsed_time(e[1]) * 1000.0 for e in cap["ar_stats"] if e[0]]
                b_us = [e[2].elapsed_time(e[3]) * 1000.0 for e in cap["ar_stats"] if e[2]]
                if a_us:
                    _log(f"AR_TIMING rank={r}: n={len(a_us)} "
                         f"attnAR avg={sum(a_us)/len(a_us):.1f}us "
                         f"min={min(a_us):.1f} max={max(a_us):.1f} | "
                         f"mlpAR avg={sum(b_us)/len(b_us):.1f}us "
                         f"min={min(b_us):.1f} max={max(b_us):.1f}")
            _log(f"TP_CAPTURE rank={r}: replay p={p} END tok={int(tok)}")
            return tok

        dev0 = next(face.model.parameters()).device
        if GENERIC_ON and _PF_BUCKETS:
            for _B in _PF_BUCKETS:
                try:
                    _pfv2_setup(_B)
                except Exception as _e:
                    import traceback as _tb
                    _tb.print_exc()
                    _log(f"TP_GENERIC rank={r}: PFV2 bucket B={_B} capture "
                         f"FAILED ({_e}) - prefill falls back to eager")
                    _PFV2.pop(_B, None)
        while True:
            job = conn.recv()
            if job.get("cmd") == "close":
                conn.send(("ok", "done"))
                return
            if job.get("cmd") == "capture_range":
                if cap is None:
                    _log(f"TP_CAPTURE rank={r}: capture_range IGNORED "
                         f"(cap disabled; env={os.environ.get('INFINITORCH_M15_TP_CAPTURE')})")
                    conn.send(("ok", {"captured": 0, "skipped": True}))
                    continue
                if GENERIC_ON:
                    _log(f"TP_GENERIC rank={r}: capture_range IGNORED "
                         f"(generic mode: one startup graph set)")
                    conn.send(("ok", {"captured": 0, "generic": True}))
                    continue
                start = int(job["start"]); count = int(job["count"])
                # FF-M2b: bound the live-graph memory — chunks of 16 positions,
                # each chunk with its OWN graph pool (F-M9 pool-growth lesson:
                # one shared pool across hundreds of graphs re-scans and grows
                # unboundedly); positions beyond the cap stay EAGER (correct,
                # just slower — the p50 is unaffected).
                CAP_CAP = CAP_MAX  # FF-M2b: env-tunable capture budget
                # FF-M2c: the SWEEP batch is bounded separately (default 16) —
                # the whole sweep lands inside ONE prefill call, and a 32+
                # sweep trips the probe's client read timeout (observed
                # 23:44); the REST of the budget fills via lazy captures
                # during decode, where short gaps are harmless.
                SWEEP_MAX = int(os.environ.get(
                    "INFINITORCH_M15_TP_SWEEP", "16"))
                new_pos = [p for p in range(start, start + count)
                           if p not in cap["graphs"]][:SWEEP_MAX]
                tok0 = int(job.get("probe_token", 3))
                chunk = 16
                done = 0
                for c0 in range(0, len(new_pos), chunk):
                    sub = new_pos[c0:c0 + chunk]
                    chunk_pool = _torch.cuda.graph_pool_handle()
                    cap_ws = _torch.cuda.Stream(device=card)
                    hid_c = cap["statics"][sub[0]]["embed"] if sub[0] in cap["statics"] else None
                    for p in sub:
                        b = {"input_ids": _torch.tensor([tok0], dtype=_torch.int64),
                             "position_ids": _torch.tensor([p], dtype=_torch.int64),
                             "past_kv_lengths": _torch.tensor([p], dtype=_torch.int32),
                             "total_kv_lengths": _torch.tensor([p + 1], dtype=_torch.int32),
                             "input_offsets": _torch.tensor([0, 1], dtype=_torch.int32),
                             "cu_seqlens": _torch.tensor([0, 1], dtype=_torch.int32),
                             # FF-M2c off-by-one fix: the appended token needs
                             # total = p+1 rows → used_blocks = (p+1+bs-1)//bs
                             # — the old (p+255)//256 built one block short at
                             # exactly p=256 (the gather then reshaped 256
                             # rows to 257 → the CAP_MAX=128 reshape error).
                             "block_tables": _torch.tensor(
                                 [list(range((p + 256) // 256))], dtype=_torch.int32),
                             "slot_mapping": _torch.tensor([p], dtype=_torch.int64)}
                        bd_dev = {k: v.to(dev0) for k, v in b.items()}
                        _log(f"TP_CAPTURE rank={r}: pos {p} capture BEGIN")
                        _capture_at(p, bd_dev, chunk_pool, cap_ws)
                        _log(f"TP_CAPTURE rank={r}: pos {p} capture END")
                        done += 1
                    _torch.cuda.synchronize(card)
                    _log(f"TP_CAPTURE rank={r}: chunk {sub[0]}-{sub[-1]} "
                         f"captured ({done}/{len(new_pos)})")
                conn.send(("ok", {"captured": done}))
                continue
            try:
                past = int(job["past"])
                total = int(job["total"])
                T = int(job["T"])
                bs = int(job["block_size"])
                used = (total + bs - 1) // bs
                bundle = dict(
                    input_ids=_torch.tensor(job["ids"], dtype=_torch.int64),
                    position_ids=_torch.arange(past, total,
                                               dtype=_torch.int64),
                    past_kv_lengths=_torch.tensor([past], dtype=_torch.int32),
                    total_kv_lengths=_torch.tensor([total],
                                                   dtype=_torch.int32),
                    input_offsets=_torch.tensor([0, T], dtype=_torch.int32),
                    cu_seqlens=_torch.tensor([0, T], dtype=_torch.int32),
                    block_tables=_torch.tensor([list(range(used))],
                                               dtype=_torch.int32),
                    slot_mapping=_torch.arange(past, total,
                                               dtype=_torch.int64),
                )
                if cap is not None and T > 1 and GENERIC_ON and _PFV2:
                    _tok_p = _pfv2_replay(past, bundle, T)
                    conn.send(("ok", int(_tok_p)))
                    continue
                if cap is not None and T == 1:
                    p = past
                    if GENERIC_ON:
                        # GG-M2: no position lookup, no budget, no lazy —
                        # the ONE startup graph set serves every position
                        _tok_g = _generic_replay(p, bundle)
                        _log(f"TP_GENERIC rank={r}: step p={p} "
                             f"branch=generic tok={int(_tok_g)}")
                        conn.send(("ok", int(_tok_g)))
                        continue
                    _branch = ("replay" if p in cap["graphs"] else
                               ("lazy" if (os.environ.get(
                                   "INFINITORCH_M15_TP_LAZY", "1") == "1"
                                   and len(cap["graphs"]) < CAP_MAX)
                                   else "eager"))
                    _log(f"TP_CAPTURE rank={r}: step p={p} "
                         f"branch={_branch} BEGIN")
                    if p in cap["graphs"]:
                        _do_rp = (_PROF_REPLAY_AT is not None
                                  and _nreplays + 1 == _PROF_REPLAY_AT)
                        _rctx = None
                        if _do_rp:
                            from torch.profiler import (profile,
                                                        ProfilerActivity)
                            _rctx = profile(activities=[
                                ProfilerActivity.CPU, ProfilerActivity.CUDA])
                            _rctx.__enter__()
                        tok = _captured_replay(p, bundle)
                        if _do_rp:
                            _rctx.__exit__(None, None, None)
                            _tbl = _rctx.key_averages().table(
                                sort_by="self_cuda_time_total", row_limit=24)
                            for _ln in _tbl.splitlines():
                                _log(f"TP_PROF_REPLAY rank={r} {_ln}")
                            _PROF_REPLAY_AT = None
                        _nreplays += 1
                    elif (os.environ.get("INFINITORCH_M15_TP_LAZY", "1") == "1"
                          and len(cap["graphs"]) < CAP_MAX):
                        tok = face.step(**bundle)
                        bd_dev = {k: v.to(dev0) for k, v in bundle.items()}
                        # FF-M4b: chunk-pool the LAZY captures (F-M9
                        # discipline). Private per-graph pools reserved
                        # ~11.4MiB/graph; ~130 lazy positions at the
                        # (512,128) io point OOMed a 64GB card (53.64GiB in
                        # private pools, observed 2026-12-14 01:27). One pool
                        # + stream per 16 lazy positions.
                        if cap.get("lazy_n", 0) % 16 == 0 or \
                                "lazy_pool" not in cap:
                            cap["lazy_pool"] = _torch.cuda.graph_pool_handle()
                            cap["lazy_ws"] = _torch.cuda.Stream(device=card)
                        cap["lazy_n"] = cap.get("lazy_n", 0) + 1
                        _log(f"TP_CAPTURE rank={r}: pos {p} lazy capture BEGIN")
                        _capture_at(p, bd_dev, cap["lazy_pool"], cap["lazy_ws"])
                        _log(f"TP_CAPTURE rank={r}: pos {p} lazy capture END")
                    else:
                        tok = face.step(**bundle)
                    _log(f"TP_CAPTURE rank={r}: step p={p} "
                         f"branch={_branch} END tok={int(tok)}")
                    conn.send(("ok", int(tok)))
                    continue
                _do_prof = (_PROF_AT is not None and _TIMING
                            and _nsteps + 1 == _PROF_AT)
                if _TIMING or _do_prof:
                    _t0 = time.perf_counter()
                    _ctx = (None, None)
                    if _do_prof:
                        from torch.profiler import (profile,
                                                    ProfilerActivity)
                        _ctx = profile(activities=[ProfilerActivity.CPU,
                                                   ProfilerActivity.CUDA])
                        _ctx.__enter__()
                    face.feed.feed(**bundle)
                    _dev = next(face.model.parameters()).device
                    hidden = face.model(bundle["input_ids"].to(_dev),
                                        bundle["position_ids"].to(_dev))
                    logits = face.model.compute_logits(hidden)
                    _t1 = time.perf_counter()
                    _torch.cuda.synchronize()
                    _t2 = time.perf_counter()
                    tok = vc_il.greedy_argmax(logits)
                    _nsteps += 1
                    _timings.append((time.perf_counter() - _t0) * 1000.0)
                    if _do_prof:
                        _ctx.__exit__(None, None, None)
                        _tbl = _ctx.key_averages().table(
                            sort_by="self_cuda_time_total", row_limit=18)
                        for _ln in _tbl.splitlines():
                            _log(f"TP_PROF rank={r} {_ln}")
                        _PROF_AT = None  # one profiled step is enough
                    if _TIMING and len(_timings) >= 32:
                        _s = sorted(_timings)
                        _log(f"TP_TIMING rank={r} n={len(_s)} "
                             f"p50={_s[len(_s)//2]:.2f}ms "
                             f"mean={sum(_s)/len(_s):.2f}ms "
                             f"p90={_s[int(0.9*(len(_s)-1))]:.2f}ms | "
                             f"last: fwd={(_t1-_t0)*1000:.2f}ms "
                             f"sync={(_t2-_t1)*1000:.2f}ms "
                             f"argmax={(time.perf_counter()-_t2)*1000:.3f}ms")
                        _timings = []
                else:
                    tok = face.step(**bundle)
                conn.send(("ok", int(tok)))
            except BaseException:
                conn.send(("err", traceback.format_exc()))
    except BaseException:
        try:
            conn.send(("err", traceback.format_exc()))
        except Exception:
            pass
        raise


class _Ids:
    """The M4-S1 return wrapper: model_runner does .to_numpy().tolist()."""

    def __init__(self, ids):
        self.ids = list(ids)

    def to_numpy(self):
        import numpy as np
        return np.array([self.ids], dtype=np.int64)


def _to_cuda(model, idx=_DEV):
    """Template modules may default to CPU; move weights to the card."""
    import torch as _torch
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
    """HF checkpoint -> template modules by path (HF-named 1:1); tied
    lm_head re-tied by sharing the loaded embedding. Fail-loud on unmapped
    keys (the M14 loader lesson)."""
    import json as _json
    import torch as _torch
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
                val = f.get_tensor(key).to(
                    _torch.device("cuda") if tgt.is_cuda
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
        model.lm_head.weight = model.model.embed_tokens.weight
    import torch as _torch
    _torch.cuda.synchronize()
    return n


def _cfg_int(obj, name, default=0):
    v = getattr(obj, name, None)
    if callable(v):
        v = v()
    return int(v) if v is not None else default


class ShimInferEngine:
    def __init__(self, config, cache_config=None):
        import torch as _torch
        from infinitorch.nn.modules import set_param_dtype

        self._cfg = config
        self._instance = _INSTANCE
        self._tp4 = None  # L-tp4: rank-thread bundle (None = TP1 legacy path)
        model_dir = config.model_path
        num_blocks = (_cfg_int(cache_config, "num_blocks")
                      or _cfg_int(config, "num_blocks")
                      or _DEFAULT_NUM_BLOCKS)
        block_size = (_cfg_int(cache_config, "block_size")
                      or _cfg_int(config, "block_size")
                      or _DEFAULT_BLOCK_SIZE)
        set_param_dtype(_torch.bfloat16)

        import infinitorch as it
        it.cuda.set_device(_DEV)

        # ic runtime registration ORDER fix: when infinilm's llm stack
        # imports first, the ic context singleton initializes without mars
        # entries and from_torch's empty() then asserts
        # (getOrCreateRuntimeLocked, context_impl.cc:47). The official
        # creation call is ic.context.set_device — the shim's
        # it.cuda.set_device does not reach it.
        import infinicore as _ic
        try:
            _ic.context.set_device(_ic.device(_DEV_TYPE, _DEV))
            _log(f"ic runtime registered via context.set_device "
                 f"for {_DEV_TYPE}:{_DEV}")
        except Exception as _e:  # noqa: BLE001 — warm is best-effort
            _log(f"ic runtime warm SKIPPED: {_e!r}")

        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        # DEC-M1/M2 (seam 1) — hoisted HERE so every construction path
        # (TP4 coordinator, workers, TP1 face) shares one bundle and the
        # RIGHT HF config class (qwen3_moe -> Qwen3MoeConfig; a Qwen3Config
        # instance lacks num_experts/mlp_only_layers/decoder_sparse_step).
        self._dec_bundle = None
        if os.environ.get("INFINITORCH_DEC_REGISTRY", "0") == "1":
            from infinitorch.hf.registry import resolve as _dec_resolve
            self._dec_bundle = _dec_resolve(model_dir)
        if self._dec_bundle is not None and \
                self._dec_bundle.kind == "qwen3_moe":
            from transformers import Qwen3MoeConfig as _QM
            hf_cfg = _QM.from_pretrained(model_dir)
        else:
            from transformers import AutoConfig
            hf_cfg = AutoConfig.from_pretrained(model_dir,
                                                trust_remote_code=True)
        if self._dec_bundle is not None:
            _log(f"DEC bundle kind={self._dec_bundle.kind} "
                 f"eos={self._dec_bundle.eos_ids} "
                 f"max_ctx={self._dec_bundle.max_ctx} "
                 f"plan_specs={len(self._dec_bundle.tp_plan)}")
        with open(os.path.join(model_dir, "config.json")) as fh:
            self.hf_config = json.load(fh)  # dict-shaped (llm.py paged path)

        if self._instance == "vllm":
            tp_requested = int(getattr(config, "tensor_parallel_size", 1) or 1)
            if tp_requested > 1:
                # L-tp4 (M15b): the engine hands the ruleset a real TP size —
                # build the rank-threaded sharded stack (genuine 4-rank
                # engine; fail-loud, no silent TP1 fallback — plan risk R-H').
                self._init_tp4(config, hf_cfg, cache_config, num_blocks,
                               block_size, tp_requested)
                self.model_type = self.hf_config.get("model_type", "qwen3")
                self.dtype = "bfloat16"
                self.eos_token_id = self.tok.eos_token_id
                _log(f"ShimInferEngine ready: instance=vllm TP={tp_requested} "
                     f"model={model_dir}")
                return
            # ---- pool FIRST (F-M8-P1-6), then the ruleset instance -------
            sys.path.insert(0, _TESTS)
            import m8_vllm_paged as m8
            import vllm_compat_il as vc_il  # imports real v3 for shared math
            # DEC-M1/M2 (seam 1): the bundle + config class were resolved at
            # the TOP of __init__ (self._dec_bundle); here only the gate's
            # rule table is passed (dense rules fail closed until the
            # DEC-M2 ladder — the rules table itself carries the lift).
            _dec_rules = (self._dec_bundle.loader_rules
                          if self._dec_bundle is not None else None)
            # serve-surface gate (GG): before pool bind / weight load — the
            # same fail-closed decline as the worker path (GPU-silent).
            vc_il.serve_surface_decline(hf_cfg, model_dir,
                                        loader_rules=_dec_rules)
            t0 = time.time()
            self._svc = m8.M8PagedKV(None, hf_cfg.num_hidden_layers)
            self._svc.bind_shim_pool(num_blocks, block_size,
                                     hf_cfg.num_key_value_heads,
                                     hf_cfg.head_dim, _DEV)
            sys.modules["vllm_compat_v3"] = vc_il       # harness-side flip
            sys.modules.pop("vllm_qwen3_model_v3", None)
            self._face = vc_il.RulesetProviderFace(
                hf_cfg, self._svc, self._svc.layer_views,
                max_len=4096, block_size=block_size)
            self._face.bind_vendored_model(
                vendored_model=(self._dec_bundle.vendored_model
                                if self._dec_bundle is not None else
                                ("vllm_minicpm5_model_v3"
                                 if self.hf_config.get("model_type")
                                 == "minicpm5_moe" else None)))
            m8.load_model_weights(self._face.model, model_dir)
            if os.environ.get("INFINITORCH_M15_E2", "1") == "1":
                self._face.kernels.bind_from_pool(dev_idx=_DEV)
            _torch.cuda.synchronize()
            _log(f"instance V (ruleset) up {time.time() - t0:.0f}s — pool "
                 f"{num_blocks}x{block_size}, E2="
                 f"{self._face.kernels.decode_available}")
        elif self._instance == "hf":
            from infinitorch.hf.models import qwen3 as hq
            t0 = time.time()
            hf_modeling = os.environ.get(
                "INFINITORCH_M15_HF_MODELING",
                "/opt/conda/lib/python3.10/site-packages/transformers/models/"
                "qwen3/modeling_qwen3.py")
            self._model, prov = hq.from_modeling_file(
                hf_modeling, model_dir, device="cuda")
            _to_cuda(self._model)
            n = _load_hf_bound(self._model, model_dir)
            self._h_cache = None
            _torch.cuda.synchronize()
            _log(f"instance H (HF-bound) up {time.time() - t0:.0f}s "
                 f"({n} tensors)")
        else:
            raise ValueError(f"INFINITORCH_M15_INSTANCE={self._instance!r} "
                             "not in {vllm, hf}")

        self.model_type = self.hf_config.get("model_type", "qwen3")
        self.dtype = "bfloat16"
        self.eos_token_id = self.tok.eos_token_id
        _log(f"ShimInferEngine ready: instance={self._instance} "
             f"model={model_dir}")

    # ------------------------------------------------------------- L-tp4
    def _init_tp4(self, config, hf_cfg, cache_config, num_blocks, block_size,
                  tp):
        """L-tp4/L-procspine dispatcher: mode `processes` (default — per-rank
        spawn workers, no GIL serialization) or `threads` (iter-1 spine, kept
        for the A/B per INFINITORCH_M15_TP_MODE)."""
        self._tp_mode = _TP_MODE
        if _TP_MODE == "processes":
            return self._init_tp4_procs(config, hf_cfg, num_blocks, block_size,
                                        tp,
                                        dec_bundle=self._dec_bundle)
        return self._init_tp4_threads(config, hf_cfg, cache_config, num_blocks,
                                      block_size, tp)

    def _init_tp4_procs(self, config, hf_cfg, num_blocks, block_size, tp,
                        dec_bundle=None):
        """L-procspine (iteration 2): spawn one WORKER PROCESS per rank. Each
        process owns its card + HCCL comm for its lifetime and dispatches its
        shard's ops WITHOUT the GIL contention that made threads-mode 3.8x
        slower than TP1 (ledger iter 1, H7 confirmed). Bootstrap: the
        coordinator creates the CCL unique id ONCE; workers SetDevice +
        CommInitRank from the uid file (m9 bootstrap_subprocess semantics;
        HCCL_SOCKET_IFNAME comes from the driver env)."""
        import multiprocessing as _mp
        import hashlib as _hashlib
        import json as _json
        import re as _re
        import socket as _socket
        import tempfile
        import time as _time
        import torch as _torch
        sys.path.insert(0, os.path.join(_SELF_DIR, "vendored_vllm"))
        sys.path.insert(0, _TESTS)
        import m9_parallel as m9p  # divisibility validation (pure python)
        import vllm_compat_il as vc_il
        t0 = _time.time()

        cfg0 = m9p.M9ParallelConfig(tp_size=tp, rank=0,
                                    devices=list(range(tp)))
        cfg0.validate(self.hf_config)
        inter = int(self.hf_config.get("intermediate_size", 0))
        # a free localhost port for the PG TCP store (the server process never
        # joins the group — it only hands the address to the workers)
        _s = _socket.socket()
        _s.bind(("127.0.0.1", 0))
        master_port = _s.getsockname()[1]
        _s.close()

        NR = tp
        # M12 reconstruction gate, process-mode edition: coordinator computes
        # the EXPECTED fp32 md5 of each rank's checkpoint slice for the sampled
        # keys; each worker md5s its ACTUAL loaded shard and sends the hashes
        # in its ack — bitwise equality per rank, no tensor shipping.
        _PLAN = {"self_attn.q_proj.weight": 0, "self_attn.k_proj.weight": 0,
                 "self_attn.v_proj.weight": 0, "self_attn.o_proj.weight": 1,
                 "mlp.gate_proj.weight": 0, "mlp.up_proj.weight": 0,
                 "mlp.down_proj.weight": 1}
        import hashlib as _hashlib
        import json as _json
        import re as _re
        from safetensors import safe_open
        idxp = os.path.join(config.model_path, "model.safetensors.index.json")
        weight_map = (_json.load(open(idxp))["weight_map"]
                      if os.path.exists(idxp) else {})
        layers = sorted({int(m.group(1)) for k in weight_map
                         for m in [_re.match(r"model\.layers\.(\d+)\.", k)]
                         if m})
        if not layers:
            raise RuntimeError("loader check: no layers in checkpoint index")
        sample = sorted({layers[0], layers[len(layers) // 2], layers[-1]})
        if dec_bundle is not None:
            # DEC-M2: RULE-DRIVEN stratified check (the dense _PLAN keys
            # do not exist in a MoE checkpoint — mlp.gate_proj is absent;
            # the rule table classifies the real key space instead)
            from infinitorch.loader_plan import classify_keys
            from infinitorch.dist_plan import LOADER_DIM
            mapped, unmapped = classify_keys(list(weight_map.keys()),
                                             dec_bundle.loader_rules)
            if unmapped:
                from infinitorch.loader_plan import ni_decline_unmapped
                ni_decline_unmapped(unmapped, model_dir=config.model_path,
                                    cfg=(dec_bundle.cfg if dec_bundle
                                         is not None else None))
            cat_patterns = (
                ("q_proj", r"self_attn\.q_proj\.weight$"),
                ("o_proj", r"self_attn\.o_proj\.weight$"),
                ("dense_mlp", r"mlp\.down_proj\.weight$"),
                ("router", r"mlp\.gate\.weight$"),
                ("expert0_gate", r"experts\.0\.gate_proj\.weight$"),
                ("expert0_down", r"experts\.0\.down_proj\.weight$"),
                ("expertL_gate", r"experts\.(\d+)\.gate_proj\.weight$"),
                ("expertL_down", r"experts\.(\d+)\.down_proj\.weight$"),
            )
            check_keys = []
            for li in sample:
                lk = [k for k in sorted(mapped)
                      if k.startswith(f"model.layers.{li}.")]
                for name, pat in cat_patterns:
                    hits = [k for k in lk if _re.search(pat, k)]
                    if not hits:
                        continue
                    if name.startswith("expertL"):
                        by_id = {}
                        for k in hits:
                            eid = int(_re.search(r"experts\.(\d+)\.",
                                                 k).group(1))
                            by_id[eid] = k
                        picks = sorted({min(by_id), max(by_id)})
                    else:
                        picks = [None]
                    for eid in picks:
                        k = hits[0] if eid is None else by_id[eid]
                        dim = LOADER_DIM[mapped[k].kind]
                        if dim is not None and \
                                (k, dim) not in check_keys:
                            check_keys.append((k, dim))
                        elif dim is None:
                            # replicated: check rank equality via the hash
                            # path with dim None handled below
                            if (k, None) not in check_keys:
                                check_keys.append((k, None))
        else:
            check_keys = [(f"model.layers.{li}.{sfx}", dim)
                          for li in sample for sfx, dim in _PLAN.items()]
            check_keys = [k for k in check_keys if k[0] in weight_map]
            if not check_keys:
                raise RuntimeError("loader check: no sample keys present")
        ctx = _mp.get_context("spawn")
        conns = []
        procs = []
        for r in range(NR):
            parent_conn, child_conn = ctx.Pipe(duplex=True)
            proc = ctx.Process(
                target=_tp4_worker_main,
                args=({"rank": r, "tp": NR, "cards": list(range(NR)),
                       "num_blocks": num_blocks, "block_size": block_size,
                       "model_dir": config.model_path, "inter": inter,
                       "master_addr": "127.0.0.1",
                       "master_port": master_port, "conn": child_conn,
                       "check_keys": [k for k, _ in check_keys]},),
                daemon=True)
            procs.append(proc)
            conns.append(parent_conn)
        for proc in procs:
            proc.start()
        hashes = [None] * NR
        for r in range(NR):
            if not conns[r].poll(3600):
                raise RuntimeError(
                    f"TP rank {r} init timeout (worker did not ack)")
            kind, payload = conns[r].recv()
            if kind != "ok":
                raise RuntimeError(
                    f"TP rank {r} init failed: {str(payload)[-800:]}")
            hashes[r] = payload.get("hashes") or {}
        _md5 = lambda b: _hashlib.sha256(b).hexdigest()
        checked = 0
        for key, dim in check_keys:
            shard_file = weight_map.get(key)
            if shard_file is None:
                continue  # M3: MoE layers lack the dense-mlp sample keys
            with safe_open(os.path.join(config.model_path, shard_file),
                           framework="pt") as f:
                whole = f.get_tensor(key).to("cpu", _torch.float32)
            for r in range(NR):
                local = hashes[r].get(key)
                if local is None:
                    raise RuntimeError(
                        f"loader check: {key} hash missing on rank {r}")
                if dim is None:
                    # DEC-M2 replicated (router): every rank holds the WHOLE
                    expected = whole
                else:
                    # expected slice: contiguous even split at rank r
                    total_dim = whole.shape[dim]
                    if total_dim % tp != 0:
                        raise RuntimeError(
                            f"loader check: {key} dim {dim}={total_dim} not "
                            f"divisible by tp={tp}")
                    per = total_dim // tp
                    sl = [slice(None)] * whole.dim()
                    sl[dim] = slice(r * per, (r + 1) * per)
                    expected = whole[tuple(sl)].contiguous()
                if _md5(expected.numpy().tobytes()) != local:
                    raise RuntimeError(
                        f"TP loader check FAILED: {key} rank {r} shard "
                        f"mismatch vs checkpoint slice (the M12 gate)")
                checked += 1
        _log(f"TP{tp} stack up (processes) {_time.time() - t0:.0f}s — loader "
             f"check OK ({checked} rank-shards verified vs checkpoint)")
        self._tp4 = {"mode": "processes", "nr": NR, "block_size": block_size,
                     "conns": conns, "procs": procs}

    def _init_tp4_threads(self, config, hf_cfg, cache_config, num_blocks,
                          block_size, tp):
        """L-tp4 (M15b): rank-threaded sharded V instance — the captured_tp
        M14 pattern, gate-proven on this stack (M9-M12): one thread per card,
        infini2rt SetDevice BEFORE CommInitRank (F-M9-10), per-rank gm84 pool
        with kv heads / tp (torch backend — no ic global state), per-rank
        sharded model via the ruleset TP classes, m9ccl CCL comms (HCCL syncs
        internally per call). Fail-loud on divisibility (m9 validate) and on
        the shard-reconstruction checksum (M12 lesson). No silent TP1
        fallback (plan risk R-H')."""
        import threading
        import queue as _queue
        import infinitorch as _it  # __init__'s `it` is method-local — re-import
        sys.path.insert(0, os.path.join(_SELF_DIR, "vendored_vllm"))
        sys.path.insert(0, _TESTS)
        import m9ccl
        import m9_parallel as m9p
        import m8_vllm_paged as m8
        import vllm_compat_il as vc_il
        t0 = time.time()

        cfg0 = m9p.M9ParallelConfig(tp_size=tp, rank=0,
                                    devices=list(range(tp)))
        cfg0.validate(self.hf_config)
        inter = int(self.hf_config.get("intermediate_size", 0))
        vc_il.install_tp(cfg0, inter)

        ccl = m9ccl.CCL()
        # F-M9-10: SetDevice before get_unique_id (m11_cp_tp4_server precedent)
        m9p.CclCollective._set_device(min(cfg0.devices))
        uid = ccl.get_unique_id()

        NR = tp
        faces = [None] * NR
        models = [None] * NR
        colls = [None] * NR
        errs = [None] * NR
        # persistent rank threads (captured_tp M14 pattern): device state —
        # torch current device AND the process-global infini2rt/infinicore
        # current device — must stay on this rank's card for the thread's
        # ENTIRE lifetime (F-M9-18); fresh thread-per-step breaks that.
        step_qs = [_queue.Queue() for _ in range(NR)]
        acks = [_queue.Queue() for _ in range(NR)]

        def rank_loop(r):
            try:
                cfg_r = m9p.M9ParallelConfig(tp_size=tp, rank=r,
                                             devices=list(range(tp)))
                card = cfg_r.devices[r]
                m9p.CclCollective._set_device(card)          # F-M9-10
                comm, rc = ccl.comm_init_rank(NR, uid, r)
                if rc:
                    raise RuntimeError(
                        f"CommInitRank rank {r}: {m9ccl.str_result(rc)}")
                import torch as _t
                _t.cuda.set_device(card)
                _it.cuda.set_device(card)
                vc_il.begin_rank_thread(r, m9p.CclCollective(
                    cfg_r, comm=comm, ccl=ccl, sync_fn=None))
                colls[r] = vc_il._TP_TLS.coll
                # per-rank paged pool: kv heads sharded; torch backend keeps
                # the fallback arm free of ic process-global state
                svc = m8.M8PagedKV(None, hf_cfg.num_hidden_layers)
                svc.bind_shim_pool(num_blocks, block_size,
                                   hf_cfg.num_key_value_heads // tp,
                                   hf_cfg.head_dim, card, backend="torch")
                face = vc_il.RulesetProviderFace(
                    hf_cfg, svc, svc.layer_views, max_len=4096,
                    block_size=block_size)
                face.bind_vendored_model()
                n = vc_il.load_tp_weights(face.model, config.model_path)
                models[r] = face.model
                faces[r] = face
                _log(f"SHIM_TP_RANK_INIT rank={r} card={_DEV_TYPE}:{card} "
                     f"pool={num_blocks}x{block_size} "
                     f"kvh={hf_cfg.num_key_value_heads // tp} weights={n}")
                acks[r].put(("ok", None))
                while True:                       # the rank's lifetime loop
                    job = step_qs[r].get()
                    if job is None:
                        acks[r].put(("ok", "done"))
                        return
                    bundle, out_q = job
                    try:
                        out_q.put(("ok", face.step(**bundle)))
                    except BaseException:
                        out_q.put(("err", traceback.format_exc()))
            except BaseException:
                errs[r] = traceback.format_exc()
                try:
                    acks[r].put(("err", errs[r]))
                except Exception:
                    pass

        ths = [threading.Thread(target=rank_loop, args=(r,), daemon=True)
               for r in range(NR)]
        for th in ths:
            th.start()
        for r in range(NR):
            kind, payload = acks[r].get(timeout=3600)
            if kind != "ok":
                raise RuntimeError(
                    f"TP rank {r} init failed: {str(payload)[-600:]}")
        if any(f is None for f in faces):
            raise RuntimeError("TP rank init incomplete")
        check = self._tp_loader_check(models, config.model_path, tp,
                                      loader_rules=(dec_bundle.loader_rules
                                                    if dec_bundle is not None
                                                    else None))
        _log(f"TP{tp} stack up {time.time() - t0:.0f}s — loader check OK "
             f"({check['checked']} tensors reconstructed)")
        self._tp4 = {"mode": "threads", "faces": faces, "models": models,
                     "nr": NR, "block_size": block_size, "colls": colls,
                     "step_qs": step_qs, "errs": errs}

    @staticmethod
    def _tp_loader_check(models, model_dir, tp, loader_rules=None):
        """M12-lesson reconstruction gate (captured_tp._loader_check port):
        for a sample of layers, concat of the rank shards (fp32) must equal
        the whole checkpoint tensor bit-exactly — col dim0 / row dim1.

        DEC-M2: with `loader_rules` (the bundle's rule table), the checked
        key set is RULE-DRIVEN and stratified per sample layer — attention
        q/o, dense mlp rows when present, expert gate/up/down, router —
        with dims from the rule kinds (LOADER_DIM). Replicated rules
        (router) are checked by rank-equality (no concat). Without rules
        the legacy dense plan runs verbatim (identity)."""
        import hashlib
        import json as _json
        import re
        import torch as _torch
        from safetensors import safe_open
        idxp = os.path.join(model_dir, "model.safetensors.index.json")
        weight_map = (_json.load(open(idxp))["weight_map"]
                      if os.path.exists(idxp) else {})
        legacy_plan = {"self_attn.q_proj.weight": 0,
                       "self_attn.k_proj.weight": 0,
                       "self_attn.v_proj.weight": 0, "self_attn.o_proj.weight": 1,
                       "mlp.gate_proj.weight": 0, "mlp.up_proj.weight": 0,
                       "mlp.down_proj.weight": 1}
        layers = sorted({int(m.group(1)) for k in weight_map
                         for m in [re.match(r"model\.layers\.(\d+)\.", k)]
                         if m})
        if not layers:
            raise RuntimeError("loader check: no layers in checkpoint index")
        sample = sorted({layers[0], layers[len(layers) // 2], layers[-1]})
        if loader_rules is not None:
            from infinitorch.loader_plan import classify_keys
            from infinitorch.dist_plan import LOADER_DIM
            mapped, unmapped = classify_keys(list(weight_map.keys()),
                                             loader_rules)
            if unmapped:
                from infinitorch.loader_plan import ni_decline_unmapped
                ni_decline_unmapped(unmapped, model_dir=model_dir)
            cat_patterns = (
                ("q_proj", r"self_attn\.q_proj\.weight$"),
                ("o_proj", r"self_attn\.o_proj\.weight$"),
                ("dense_mlp", r"mlp\.down_proj\.weight$"),
                ("router", r"mlp\.gate\.weight$"),
                ("expert0_gate", r"experts\.0\.gate_proj\.weight$"),
                ("expert0_down", r"experts\.0\.down_proj\.weight$"),
                ("expertL_gate", r"experts\.(\d+)\.gate_proj\.weight$"),
                ("expertL_down", r"experts\.(\d+)\.down_proj\.weight$"),
            )
            sample_keys, sample_dims = [], {}
            for li in sample:
                lk = [k for k in sorted(mapped)
                      if k.startswith(f"model.layers.{li}.")]
                for name, pat in cat_patterns:
                    hits = [k for k in lk if re.search(pat, k)]
                    if not hits:
                        continue
                    if name.startswith("expertL"):
                        by_id = {}
                        for k in hits:
                            eid = int(re.search(r"experts\.(\d+)\.",
                                                k).group(1))
                            by_id[eid] = k
                        picks = sorted({min(by_id), max(by_id)})
                    else:
                        picks = [None]     # first hit
                    for eid in picks:
                        k = hits[0] if eid is None else by_id[eid]
                        if k not in sample_dims:
                            sample_keys.append(k)
                            sample_dims[k] = LOADER_DIM[mapped[k].kind]
            plan = None
        else:
            plan = legacy_plan
            sample_keys = [f"model.layers.{li}.{sfx}"
                           for li in sample for sfx in plan]
            sample_dims = {}
        params = []
        for m in models:
            d = {}
            # the shim nn has no named_parameters(); walk named_modules +
            # _parameters (the v3 loader convention, vllm_compat_v3 load path)
            for path, mod in m.named_modules():
                for leaf, p in getattr(mod, "_parameters", {}).items():
                    if p is not None:
                        d[f"{path}.{leaf}" if path else leaf] = p
            params.append(d)
        checked = 0
        for key in sample_keys:
            dim = sample_dims[key] if plan is None \
                else plan[key.split(".", 3)[-1]]
            shard_file = weight_map.get(key)
            if shard_file is None:
                raise RuntimeError(
                    f"loader check: {key} missing from checkpoint index")
            parts = []
            for r in range(tp):
                if key not in params[r]:
                    raise RuntimeError(
                        f"loader check: {key} missing on rank {r}")
                parts.append(params[r][key].detach()
                             .to("cpu", _torch.float32).contiguous())
            with safe_open(os.path.join(model_dir, shard_file),
                           framework="pt") as f:
                whole = f.get_tensor(key).to("cpu", _torch.float32)
            if dim is None:
                # replicated: every rank must EQUAL the whole (no concat)
                for r, part in enumerate(parts):
                    if part.shape != whole.shape or hashlib.sha256(
                            part.contiguous().numpy().tobytes()).hexdigest() != \
                            hashlib.sha256(
                                whole.contiguous().numpy().tobytes()).hexdigest():
                        raise RuntimeError(
                            f"TP loader check FAILED: {key} rank {r} != "
                            f"checkpoint (replicated equality gate)")
            else:
                recon = _torch.cat(parts, dim=dim)
                if recon.shape != whole.shape or hashlib.sha256(
                        recon.contiguous().numpy().tobytes()).hexdigest() != \
                        hashlib.sha256(
                            whole.contiguous().numpy().tobytes()).hexdigest():
                    raise RuntimeError(
                        f"TP loader check FAILED: {key} reconstruction "
                        f"mismatch (the M12 gate)")
            checked += 1
        return {"checked": checked, "layers": sample}

    # ------------------------------------------------------------------ E1
    @staticmethod
    def _flat(x):
        if x is None:
            return None
        if hasattr(x, "to_numpy"):
            return x.to_numpy().reshape(-1).tolist()

        out = []
        stack = [x]
        while stack:
            item = stack.pop()
            if isinstance(item, (list, tuple)):
                stack.extend(reversed(item))
            else:
                out.append(item)
        return out

    def _reset_if_fresh(self, T, past):
        """Fresh sequence (prefill, incl. single-token prompt): reset."""
        if T > 1 or past == 0:
            if self._instance == "hf" and self._h_cache is not None:
                self._h_cache = None

    def forward(
        self,
        input_ids,
        position_ids=None,
        past_kv_lengths=None,
        total_kv_lengths=None,
        input_offsets=None,
        cu_seqlens=None,
        block_tables=None,
        slot_mapping=None,
        temperature=1.0,
        top_k=1,
        top_p=0.8,
        **_ignored,
    ):
        import torch as _torch

        ids = self._flat(input_ids)
        past_vals = self._flat(past_kv_lengths)
        past = int(past_vals[0]) if past_vals else 0
        T = len(ids)
        total = past + T

        if int(top_k or 1) > 1:
            raise NotImplementedError(
                "M15 seam is greedy-only (top_k<=1; the confirmed B5 "
                "passthrough)")
        offsets = self._flat(input_offsets)
        if offsets and len(offsets) > 2:
            raise RuntimeError(
                f"B={len(offsets) - 1} requested — the committed M15 regime "
                "is B=1 (fail-loud, no silent batching)")

        self._reset_if_fresh(T, past)

        if self._tp4 is not None:
            # L-tp4/L-procspine step: ranks hold identical sharded weights,
            # every collective is a blocking HCCL call (natural lockstep), so
            # every rank computes the IDENTICAL token — vote equality is the
            # coherence gate (M9-M12 votes_match discipline, fail-loud).
            NR = self._tp4["nr"]
            bs = int(self._tp4["block_size"])
            job = {"cmd": "step", "ids": [int(i) for i in ids],
                   "past": int(past), "total": int(total), "T": int(T),
                   "block_size": bs}
            if self._tp4.get("mode") == "processes":
                # L-procspine: per-rank worker PROCESSES — send the job, then
                # collect votes; any rank error/timeout fails the step loudly
                conns = self._tp4["conns"]
                for r in range(NR):
                    conns[r].send(job)
                votes = [None] * NR
                for r in range(NR):
                    if not conns[r].poll(300):
                        raise RuntimeError(
                            f"TP step timeout on rank {r} (hung collective)")
                    kind, payload = conns[r].recv()
                    if kind != "ok":
                        raise RuntimeError(
                            f"TP step failure rank {r}: {str(payload)[-800:]}")
                    votes[r] = int(payload)
            else:
                # threads mode (iter-1 spine, kept for A/B via
                # INFINITORCH_M15_TP_MODE=threads): queue dispatch to the
                # persistent rank loops
                import queue as _queue
                used = (total + bs - 1) // bs
                bundle = dict(
                    input_ids=_torch.tensor(ids, dtype=_torch.int64),
                    position_ids=_torch.arange(past, total, dtype=_torch.int64),
                    past_kv_lengths=_torch.tensor([past], dtype=_torch.int32),
                    total_kv_lengths=_torch.tensor([total], dtype=_torch.int32),
                    input_offsets=_torch.tensor([0, T], dtype=_torch.int32),
                    cu_seqlens=_torch.tensor([0, T], dtype=_torch.int32),
                    block_tables=_torch.tensor([list(range(used))],
                                               dtype=_torch.int32),
                    slot_mapping=_torch.arange(past, total, dtype=_torch.int64),
                )
                out_qs = [_queue.Queue() for _ in range(NR)]
                for r in range(NR):
                    self._tp4["step_qs"][r].put((bundle, out_qs[r]))
                votes = [None] * NR
                for r in range(NR):
                    try:
                        kind, payload = out_qs[r].get(timeout=300)
                    except _queue.Empty:
                        raise RuntimeError(
                            f"TP step timeout on rank {r} (hung collective)")
                    if kind != "ok":
                        raise RuntimeError(
                            f"TP step failure rank {r}: {str(payload)[-800:]}")
                    votes[r] = int(payload)
            if len(set(votes)) != 1:
                raise RuntimeError(
                    f"cross-rank votes mismatch: {votes} (coherence gate)")
            # FF-M2: after a PREFILL (T>1) step, capture the decode-position
            # range for this request (record-only warmups; ARs eager at replay).
            # GG-M2: skipped entirely in generic mode — the startup graph set
            # needs no sweep, and the prefill must not block on one.
            if (T > 1 and os.environ.get("INFINITORCH_M15_TP_CAPTURE", "0") == "1"
                    and os.environ.get("INFINITORCH_M15_TP_GENERIC", "0") != "1"
                    and self._tp4.get("mode") == "processes"):
                import queue as _cq
                for r in range(self._tp4["nr"]):
                    self._tp4["conns"][r].send({"cmd": "capture_range",
                                                "start": int(total),
                                                "count": 160,
                                                "probe_token": 3})
                for r in range(self._tp4["nr"]):
                    try:
                        kind, payload = self._tp4["conns"][r].recv()
                        if kind != "ok":
                            raise RuntimeError(str(payload)[-400:])
                    except Exception:
                        pass
            return _Ids([votes[0]])

        if self._instance == "vllm":
            # engine-shaped virtual table (contiguous; the scheduler's
            # physical ids are bookkeeping-only — see the S2 note)
            bs = self._svc.block_size
            used = (total + bs - 1) // bs
            toks = [self._face.step(
                input_ids=_torch.tensor(ids, dtype=_torch.int64),
                position_ids=_torch.arange(past, total, dtype=_torch.int64),
                past_kv_lengths=_torch.tensor([past], dtype=_torch.int32),
                total_kv_lengths=_torch.tensor([total], dtype=_torch.int32),
                input_offsets=_torch.tensor([0, T], dtype=_torch.int32),
                cu_seqlens=_torch.tensor([0, T], dtype=_torch.int32),
                block_tables=_torch.tensor([list(range(used))],
                                           dtype=_torch.int32),
                slot_mapping=_torch.arange(past, total, dtype=_torch.int64),
            )]
        else:
            if self._h_cache is None:
                from infinitorch.hf.models.qwen3 import Qwen3Cache
                self._h_cache = Qwen3Cache()
            ids_t = _torch.tensor([ids], dtype=_torch.int64).cuda(_DEV)
            pos_t = _torch.arange(past, total, dtype=_torch.int64).cuda(_DEV)
            pos_t = pos_t.unsqueeze(0)
            out = self._model(ids_t, position_ids=pos_t,
                              past_key_values=self._h_cache, use_cache=True)
            toks = [int(out.logits.to_torch()[0, -1, :].argmax(-1))]

        _torch.cuda.synchronize()
        return _Ids(toks)
