"""FF-M1 prototype — piecewise captured decode runner, 4 ranks (campaign
shim-tp4-8b rearm, MILESTONES-shim-tp4-8b-rearm-20261213.md).

Decisive gates:
  G1  piecewise-eager tokens == face.step tokens (op-order replication check)
  G2  captured tokens/logits == piecewise-eager tokens/logits at the span (bitwise)
  G3  captured-step wall < piecewise-eager-step wall at the span

Design laws (MILESTONES doc, M9/M14 proven): torch-only whole-layer segments;
foreign_stream_attach as the only stream mechanism; retained fixed-address
handles; ARs EAGER between segment replays (probe 2026-12-13 08:45: nccl
all_reduce does NOT survive CUDA-graph capture on this fork); span-scoped
capture (FF-M1 captures ONE span; the sweep is FF-M2). The runner is
harness-side: it reproduces Qwen3DecoderLayer.forward's op order piecewise,
calling the ruleset modules' pieces (the model file is untouched).
"""
import os
import sys
import socket
import time
import datetime
import json
import multiprocessing as mp

W = "/private/zenghua/worktrees-xstream-20261207"
S = os.environ.get("GG_TREE", f"{W}/shim-v3-batched")   # the BATCHED fork
QREPO = f"{W}/InfiniTensorWorktree-qwen3-235b"
IL = f"{QREPO}/InfiniLM"
MODEL = "/private/zenghua/Qwen3-8B"
SPAN = int(os.environ.get("FF_SPAN", "128"))      # capture span (past == SPAN)
N_GEN = int(os.environ.get("FF_N", "64"))
NL = 36                                            # num_hidden_layers


def worker(rank, port, conn, cards):
    sys.path.insert(0, os.path.join(S, "vendored_vllm"))
    sys.path.insert(0, f"{S}/tests")
    import torch
    import torch.nn.functional as F
    import torch.distributed as td
    from transformers import Qwen3Config
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    card = cards[rank]
    try:
        torch.cuda.set_device(card)
        td.init_process_group(backend="nccl", world_size=4, rank=rank,
                              timeout=datetime.timedelta(seconds=180))
        torch.cuda.set_device(card)  # PG init resets current device to 0 — re-set
        try:
            from infinitorch.services.foreign_stream import foreign_stream_attach
            # DEFERRED to FF-M2: calling attach before face build routed every
            # model-side allocation to cuda:0 on this build (aten->infinicore
            # stream takeover resets the torch current device; observed 2026-12-13).
            # The M0 stream contract carries ordering without the attach.
            # foreign_stream_attach()
            fs_note = "deferred (M0 contract carries ordering)"
        except Exception as e:
            fs_note = f"unavailable ({e!r:.60})"
        import torch as _t

        import vllm_compat_il as vc_il
        import m8_vllm_paged as m8
        from infinitorch import from_torch
        vc_il.install_tp(vc_il.TPConfig(4, rank, list(cards)),
                         int(json.load(open(os.path.join(MODEL, "config.json")))
                              .get("intermediate_size", 0)))
        vc_il.begin_rank_thread(rank, vc_il.TorchDistCollective(rank=rank))
        hf_cfg = Qwen3Config.from_pretrained(MODEL)
        hf_dict = json.load(open(os.path.join(MODEL, "config.json")))
        num_blocks, block_size = 128, 256
        # law 2/3: ic warm in the E0 order, then ic-arena pool — the storage
        # must live OUTSIDE torch's allocator or capture reads raise
        # cudaErrorStreamCaptureImplicit (observed with backend="torch").
        import infinitorch as _it
        import infinicore as _ic
        _it.cuda.set_device(card)
        _ic.context.set_device(_ic.device("mars", card))
        svc = m8.M8PagedKV(None, hf_cfg.num_hidden_layers)
        svc.bind_shim_pool(num_blocks, block_size,
                           hf_cfg.num_key_value_heads // 4, hf_cfg.head_dim,
                           card, backend="ic")
        face = vc_il.RulesetProviderFace(hf_cfg, svc, svc.layer_views,
                                         max_len=4096, block_size=block_size)
        face.bind_vendored_model()
        n_w = vc_il.load_tp_weights(face.model, MODEL)

        # device diagnostic (FF-M1 debug): where did the weights land?
        named = {}
        for path, mod in face.model.named_modules():
            for leaf, p in getattr(mod, "_parameters", {}).items():
                if p is not None:
                    named[f"{path}.{leaf}" if path else leaf] = p
        diag = {"current": torch.cuda.current_device(),
                "first_params": {k: str(v.device) for k, v in list(named.items())[:4]},
                "pool_dev": str(svc.views[0][0].device),
                "rank_card": card}
        conn.send(("diag", diag))

        model = face.model
        layers = model.model.layers
        final_norm = model.model.norm
        dev = next(model.parameters()).device

        def ar(t):
            td.all_reduce(t)
            return t

        # FF_AR_IN_GRAPH: the in-graph ARs run on a DEDICATED captured PG —
        # capturing collectives on the DEFAULT pg poisons subsequent eager
        # collectives on it (probe v4 2026-12-14: dedicated pg → 36/36
        # captured ARs replay correct AND eager default-pg ARs stay sane AND
        # interleaving green; shared pg → NaN everywhere).
        ar_gpg = td.new_group(ranks=[0, 1, 2, 3], backend="nccl")

        def ar_g(t):
            td.all_reduce(t, group=ar_gpg)
            return t

        # ------- piecewise runner (exact Qwen3DecoderLayer op order) -------
        def segA_li(li, hidden, residual, positions_t):
            """ln1(fused) -> q/k/v -> qk_norm -> rope -> scores(cached mask)
            -> pool append -> o_proj partial GEMM. NO collective inside."""
            layer = layers[li]
            att = layer.self_attn
            if residual is None:
                residual = hidden
                hidden = layer.input_layernorm(hidden)
            else:
                hidden, residual = layer.input_layernorm(hidden, residual)
            T = 1
            q = att.q_proj(hidden).to_torch().clone()
            k = att.k_proj(hidden).to_torch().clone()
            v = att.v_proj(hidden).to_torch().clone()
            q_by = att.q_norm(from_torch(q.view(T, att.num_heads, att.head_dim)))
            k_by = att.k_norm(from_torch(k.view(T, att.num_kv_heads, att.head_dim)))
            q = q_by.to_torch().clone().reshape(T, att.q_size)
            k = k_by.to_torch().clone().reshape(T, att.kv_size)
            q, k = att.rotary_emb(positions_t, q, k)
            attn_out = att.attn(q, k, v)
            partial = att.o_proj.forward_partial(attn_out)
            return partial, residual

        def segB_li(li, partial, residual):
            """+residual -> post_ln(fused) -> gate/up -> silu*mul -> down
            partial GEMM. NO collective inside. Returns (partial, residual)."""
            layer = layers[li]
            hidden = partial
            if residual is not None:
                hidden, residual = layer.post_attention_layernorm(hidden, residual)
            else:
                hidden = layer.post_attention_layernorm(hidden)
            gate = layer.mlp.gate_proj(hidden).to_torch().clone()
            up = layer.mlp.up_proj(hidden).to_torch().clone()
            h = F.silu(gate) * up
            partial = layer.mlp.down_proj.forward_partial(from_torch(h.contiguous()))
            return partial, residual

        def _tt(t):
            return t if isinstance(t, torch.Tensor) else t.to_torch()

        _dumped = {"e": False, "c": False}
        _last_sums = {"e": None, "c": None}   # FF-M1b: aligned 72-sum vectors

        def piecewise_eager(ids_t, positions_t):
            hidden = model.model.embed_tokens(ids_t)
            residual = None
            _dump = os.environ.get("FF_DBG_LAYERS", "0") == "1" and \
                not _dumped["e"]
            sums = [] if _dump else None
            for li in range(NL):
                p, residual = segA_li(li, hidden, residual, positions_t)
                ar(p)
                if _dump:
                    torch.cuda.synchronize()
                    sums.append(round(float(p.float().sum()), 5))
                p, residual = segB_li(li, p, residual)
                hidden = p
                ar(p)
                if _dump:
                    torch.cuda.synchronize()
                    sums.append(round(float(p.float().sum()), 5))
            if _dump:
                _dumped["e"] = True
                _last_sums["e"] = sums
                print("[ff-proto] EAGER_LAYERS rank=%d sums=%s" % (rank, sums), flush=True)
            final = from_torch(_tt(residual) + _tt(hidden))
            logits = model.compute_logits(final_norm(final))
            torch.cuda.synchronize()
            return vc_il.greedy_argmax(logits), logits.to_torch()

        def bundle(tok, past):
            bs = 256
            used = (past + 1 + bs - 1) // bs
            return dict(
                input_ids=torch.tensor([tok], dtype=torch.int64),
                position_ids=torch.tensor([past], dtype=torch.int64),
                past_kv_lengths=torch.tensor([past], dtype=torch.int32),
                total_kv_lengths=torch.tensor([past + 1], dtype=torch.int32),
                input_offsets=torch.tensor([0, 1], dtype=torch.int32),
                cu_seqlens=torch.tensor([0, 1], dtype=torch.int32),
                block_tables=torch.tensor([list(range(used))], dtype=torch.int32),
                slot_mapping=torch.tensor([past], dtype=torch.int64),
            )

        def face_step(tok, past):
            return face.step(**bundle(tok, past))

        def to_dev(b):
            dev = next(model.parameters()).device
            return {k: v.to(dev) for k, v in b.items()}

        # -------- G1: piecewise-eager == face.step (replication check) ------
        g1 = []
        for ttot in (10, 64):
            tok = 500 + ttot
            cur = 0   # FF-M4c: write slots 0..4 too — the m9-era start at 5
            probe = 11  # left slots 0..4 as UNINITIALIZED arena reads (the
            while cur < ttot:  # residual run-to-run drift/saturation source)
                face_step(probe, cur)
                probe = (probe * 31 + 7) % 150000
                cur += 1
            t_a = face_step(tok, ttot)
            b = to_dev(bundle(tok, ttot))
            t_b, _ = piecewise_eager(b["input_ids"], b["position_ids"])
            g1.append((ttot, int(t_a), int(t_b), t_a == t_b))
        conn.send(("g1", g1))
        if not all(x[3] for x in g1):
            raise RuntimeError(f"G1 FAILED (piecewise != face.step): {g1}")
        conn.send(("g1_ok", {"rank": rank, "foreign_stream": fs_note, "weights": n_w}))

        # -------- advance to the capture span (eager, face.step) ------------
        cur = 64
        probe = 31
        while cur < SPAN:
            face_step(probe, cur)
            probe = (probe * 31 + 7) % 150000
            cur += 1
        # one eager piecewise step at past=SPAN: warms rope[SPAN] + mask(SPAN+1)
        tok0 = 900
        piecewise_eager(to_dev(bundle(tok0, SPAN))["input_ids"],
                        to_dev(bundle(tok0, SPAN))["position_ids"])
        torch.cuda.synchronize()

        # -------- capture: 72 segment graphs at the span ---------------------
        # static inputs + pre-warm: ALL capture-read tensors must be allocated
        # on a NON-legacy stream (allocated on the legacy default stream, they
        # make capture insert a forbidden legacy-dependency — the exact
        # StreamCaptureImplicit error). The warm step also fills the rope/mask
        # caches inside the same stream context.
        H = int(hf_dict["hidden_size"])
        warm_stream = torch.cuda.Stream()
        tok0 = 900
        with torch.cuda.stream(warm_stream):
            s_hidden0 = torch.zeros(1, H, dtype=torch.bfloat16, device=dev)
            s_pos = torch.zeros(1, dtype=torch.int64, device=dev)
            b0 = to_dev(bundle(tok0, SPAN))
            piecewise_eager(b0["input_ids"], b0["position_ids"])
        torch.cuda.current_stream().wait_stream(warm_stream)
        torch.cuda.synchronize()

        def segA_capture(li, hidden, residual):
            return segA_li(li, hidden, residual, s_pos)

        def segB_capture(li, partial, residual):
            return segB_li(li, partial, residual)

        # warmup the exact captured chains on a side stream (executes; the
        # pool append is idempotent-in-value for a fixed input)
        s = torch.cuda.Stream()
        hid = s_hidden0.clone()
        res = None
        _warm_g = torch.ones(8, dtype=torch.bfloat16, device=dev)
        with torch.cuda.stream(s):
            ar_g(_warm_g)   # warm the captured PG (one real collective)
        torch.cuda.synchronize(dev)
        for li in range(NL):
            with torch.cuda.stream(s):
                p, res = segA_capture(li, hid, res)
                ar(p)
                p, res = segB_capture(li, p, res)
            hid = p
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        vc_il.set_capture_mode(True)   # captured regions go wrapper-free
        vc_il.set_capture_position(SPAN)  # rope rows baked for the span

        gsA, gsB = [None] * NL, [None] * NL
        # FF-M1b ROOT CAUSE (found 2026-12-14): layer-0's gA must read the
        # s_hidden0 STATIC ITSELF — the earlier `.clone()` baked a different
        # address that stayed zeros, so every captured replay computed layer 0
        # on an all-zeros embedding (deterministic, TP-coherent, wrong). The
        # sub-graph ops bisect proved every shim op is capture-faithful; only
        # this feed wiring was broken. (The serving _capture_at retains
        # st["embed"] correctly — this was proto-only.)
        hid, res = s_hidden0, None
        pool = torch.cuda.graph_pool_handle()
        cap_stream = torch.cuda.Stream(device=dev)
        # P3-on-captured (2026-12-14): the ARs are HALF the replay step
        # (nccl 10.31ms of ~21ms CUDA, 48.7% + 8.8ms CPU dispatch) — and the
        # AR-in-capture probe v2 (/tmp/ar_cap_probe2.py) PROVED hccl ARs
        # recorded on a dedicated side stream EXECUTE correctly at replay
        # (all ranks sum=40960 == (1+2+3+4)*4096, deterministic). The 08:45
        # "ARs don't survive capture" probe was a stream-discipline artifact.
        # FF_AR_IN_GRAPH=1: ONE graph per layer = segA -> AR -> segB -> AR
        # (zero eager ARs, zero per-layer syncs; stream ordering carries the
        # chain).
        _AR_IN_GRAPH = os.environ.get("FF_AR_IN_GRAPH", "0") == "1"
        gL = [None] * NL
        # ctx buffers must be allocated on a NON-legacy stream: the advance
        # loop's table_t (legacy-allocated) read inside capture raises
        # StreamCaptureImplicit — re-feed under cap_stream (law 3, row 7).
        with torch.cuda.stream(cap_stream):
            face.feed.feed(**to_dev(bundle(probe, SPAN)))
        if _AR_IN_GRAPH:
            for li in range(NL):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool, stream=cap_stream):
                    pA, res_out = segA_capture(li, hid, res)
                    ar_g(pA)   # dedicated captured PG (probe v4)
                    pB, resB_out = segB_capture(li, pA, res_out)
                    ar_g(pB)
                gL[li] = (g, pA, res_out, pB, resB_out)
                hid, res = pB, resB_out
        else:
            for li in range(NL):
                gA = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gA, pool=pool, stream=cap_stream):
                    pA, res_out = segA_capture(li, hid, res)
                gsA[li] = (gA, pA, res_out)
                gB = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gB, pool=pool, stream=cap_stream):
                    pB, resB_out = segB_capture(li, pA, res_out)  # segA residual feeds segB
                # FF-M1b ROOT CAUSE #2 (found 2026-12-14): the capture chain must
                # carry segB's ACCUMULATED residual (resB_out) to the next layer —
                # carrying segA's res_out baked layer li+1's residual to the WRONG
                # address (layer 0's is s_hidden0 itself, which replay overwrites
                # with the embedding) → divergence at layer-1 segA (index 2).
                gsB[li] = (gB, pB, resB_out)
                hid, res = pB, resB_out
        vc_il.set_capture_mode(False)  # eager reference runs on the real path
        vc_il._CAPTURE_POS[0] = None
        torch.cuda.synchronize()
        # the final norm+logits stays EAGER (reads graph-pool tensors)
        conn.send(("captured", {"rank": rank, "graphs": NL if _AR_IN_GRAPH else 2 * NL,
                                "ar_in_graph": _AR_IN_GRAPH}))



        def captured_step(p, tok):
            # position-keyed: graphs for p carry p's gather shape, slot, rope
            # rows — replay writes p's CURRENT position (never a pin).
            emb = model.model.embed_tokens(
                torch.tensor([tok], dtype=torch.int64, device=dev))
            emb = emb if isinstance(emb, torch.Tensor) else emb.to_torch()
            s_hidden0.copy_(emb)
            s_pos.copy_(torch.tensor([p], dtype=torch.int64, device=dev))
            hid = s_hidden0
            res = None
            _want_c = os.environ.get("FF_DBG_LAYERS", "0") == "1" and \
                not _dumped["c"]
            sums = [] if _want_c else None
            if _AR_IN_GRAPH:
                # AR-in-graph: no eager ARs, no per-layer syncs (single-stream
                # ordering carries the chain); debug dumps sync per layer
                for li in range(NL):
                    g, pA, res_out, pB, resB_out = gL[li]
                    g.replay()
                    if res is None:
                        res = res_out
                    if sums is not None:
                        torch.cuda.synchronize(dev)
                        sums.append(round(float(pA.float().sum()), 5))
                        sums.append(round(float(pB.float().sum()), 5))
                    hid, res = pB, resB_out
                torch.cuda.synchronize(dev)
            else:
                for li in range(NL):
                    gA, pA, res_out = gsA[li]
                    gA.replay()
                    torch.cuda.synchronize(dev)   # HCCL does not order vs default-stream work
                    if res is None:
                        res = res_out
                    ar(pA)
                    torch.cuda.synchronize(dev)   # AR on nccl stream: sync BEFORE gB reads pA
                    if sums is not None:          # FF-M1b: align with eager (pA post-AR)
                        sums.append(round(float(pA.float().sum()), 5))
                    gB, pB, resB_out = gsB[li]
                    gB.replay()
                    torch.cuda.synchronize(dev)   # before the down AR
                    ar(pB)
                    torch.cuda.synchronize(dev)   # before the next layer reads pB
                    hid, res = pB, resB_out
                    if sums is not None:
                        sums.append(round(float(pB.float().sum()), 5))
            final = from_torch(_tt(res) + _tt(hid))
            logits = model.compute_logits(final_norm(final))
            torch.cuda.synchronize()
            if sums is not None:
                _dumped["c"] = True
                _last_sums["c"] = sums
                conn.send(("layer_sums", {"rank": rank, "sums": sums,
                                          "logits_sum": round(float(_tt(logits).float().sum()), 5),
                                          "logits_max": int(_tt(logits).argmax()),
                                          "tok": tok}))
            final = from_torch(_tt(res) + _tt(hid))
            logits = model.compute_logits(final_norm(final))
            torch.cuda.synchronize()
            return vc_il.greedy_argmax(logits), logits.to_torch()

        def eager_step(tok):
            b = to_dev(bundle(tok, SPAN))
            return piecewise_eager(b["input_ids"], b["position_ids"])

        # -------- G2-span: position-matched A/B (the mechanics gate) ---------
        # Both paths at past=SPAN, same token tok0, same pool state — NO cross-
        # position confound (the serving-flow A/B below IS cross-position: the
        # span graphs bake slot/rope/window for SPAN — a known scope law, not
        # a mechanics break). Dumps forced fresh so both 72-sum vectors
        # describe exactly this computation. Slot SPAN gets tok0-derived k/v
        # from BOTH paths (value-idempotent overwrite).
        _dumped["e"] = False
        _dumped["c"] = False
        b_span = to_dev(bundle(tok0, SPAN))
        face.feed.feed(**b_span)   # eager ctx must describe THIS position
        t_e, lg_e = piecewise_eager(b_span["input_ids"], b_span["position_ids"])
        t_c, lg_c = captured_step(SPAN, tok0)
        torch.cuda.synchronize()
        es, cs = _last_sums["e"], _last_sums["c"]
        first_div = next((i for i, (a, b2) in enumerate(zip(es or [], cs or []))
                          if a != b2), None)
        conn.send(("g2_span", {"rank": rank,
                               "tok_match": int(t_e) == int(t_c),
                               "tok_e": int(t_e), "tok_c": int(t_c),
                               "sums_match": es == cs,
                               "n_e": len(es) if es else 0,
                               "n_c": len(cs) if cs else 0,
                               "first_div_idx": first_div,
                               "div_e": es[first_div] if first_div is not None else None,
                               "div_c": cs[first_div] if first_div is not None else None}))
        # replay determinism: a SECOND captured replay at the span must be
        # bitwise-stable (replay #1 correct / replay #2+ crash was the serving
        # signature — check it at proto scale too)
        _dumped["c"] = False
        t_c2, _ = captured_step(SPAN, tok0)
        conn.send(("g2_span_r2", {"rank": rank, "tok": int(t_c2),
                                  "sums_match_r1": _last_sums["c"] == cs,
                                  "tok_match_r1": int(t_c2) == int(t_c)}))

        # -------- FF-M1c: per-op capture bisect (FF_DBG_OPS=1) ---------------
        # G2-span verdict 2026-12-14: the captured chain diverges from eager at
        # INDEX 0 (layer-0 segA post-AR: eager ~1.0 vs captured ~0.02) while
        # staying TP-coherent and replay-deterministic — a shim op INSIDE the
        # captured region computes a wrong-but-stable function. Bisect layer-0
        # segA into six chained sub-graphs; dump per-op sums eager vs captured;
        # the first mismatching stage names the broken op class.
        if os.environ.get("FF_DBG_OPS", "0") == "1":
            layer0 = layers[0]
            att0 = layer0.self_attn
            T1 = 1
            ops_stream = torch.cuda.Stream()
            ops_pool = torch.cuda.graph_pool_handle()
            s_ln_in = torch.zeros(1, H, dtype=torch.bfloat16, device=dev)

            def _sum(t):
                torch.cuda.synchronize()
                tt = t if isinstance(t, torch.Tensor) else t.to_torch()
                return round(float(tt.float().sum()), 5)

            def _run_ops_eager(x):
                o = {}
                ln = layer0.input_layernorm(x)
                o["ln"] = ln
                q = att0.q_proj(ln).to_torch().clone()
                k = att0.k_proj(ln).to_torch().clone()
                v = att0.v_proj(ln).to_torch().clone()
                o["q"], o["k"], o["v"] = q, k, v
                q_by = att0.q_norm(from_torch(
                    q.view(T1, att0.num_heads, att0.head_dim)))
                k_by = att0.k_norm(from_torch(
                    k.view(T1, att0.num_kv_heads, att0.head_dim)))
                q2 = q_by.to_torch().clone().reshape(T1, att0.q_size)
                k2 = k_by.to_torch().clone().reshape(T1, att0.kv_size)
                o["q2"], o["k2"] = q2, k2
                qr, kr = att0.rotary_emb(s_pos, q2, k2)
                o["qr"], o["kr"] = qr, kr
                ao = att0.attn(qr, kr, v)
                o["attn"] = ao
                o["pp"] = att0.o_proj.forward_partial(ao)
                return o

            # eager reference pass doubles as the warm (capture OFF)
            with torch.cuda.stream(ops_stream):
                s_ln_in.copy_(s_hidden0)
                e = _run_ops_eager(s_ln_in)
            torch.cuda.current_stream().wait_stream(ops_stream)
            torch.cuda.synchronize()
            e_sums = {kk: _sum(vv) for kk, vv in e.items()}

            # capture the six chained sub-graphs (mode ON, position SPAN)
            vc_il.set_capture_mode(True)
            vc_il.set_capture_position(SPAN)
            with torch.cuda.stream(ops_stream):
                g_ln = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_ln, pool=ops_pool, stream=ops_stream):
                    ln_c = layer0.input_layernorm(s_ln_in)
                g_qkv = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_qkv, pool=ops_pool, stream=ops_stream):
                    q_c = att0.q_proj(ln_c).to_torch().clone()
                    k_c = att0.k_proj(ln_c).to_torch().clone()
                    v_c = att0.v_proj(ln_c).to_torch().clone()
                g_norm = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_norm, pool=ops_pool, stream=ops_stream):
                    q_by = att0.q_norm(from_torch(
                        q_c.view(T1, att0.num_heads, att0.head_dim)))
                    k_by = att0.k_norm(from_torch(
                        k_c.view(T1, att0.num_kv_heads, att0.head_dim)))
                    q2_c = q_by.to_torch().clone().reshape(T1, att0.q_size)
                    k2_c = k_by.to_torch().clone().reshape(T1, att0.kv_size)
                g_rope = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_rope, pool=ops_pool, stream=ops_stream):
                    qr_c, kr_c = att0.rotary_emb(s_pos, q2_c, k2_c)
                g_attn = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_attn, pool=ops_pool, stream=ops_stream):
                    ao_c = att0.attn(qr_c, kr_c, v_c)
                g_oproj = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_oproj, pool=ops_pool, stream=ops_stream):
                    pp_c = att0.o_proj.forward_partial(ao_c)
            torch.cuda.current_stream().wait_stream(ops_stream)
            torch.cuda.synchronize()
            vc_il.set_capture_mode(False)
            vc_il._CAPTURE_POS[0] = None
            torch.cuda.synchronize()

            # captured replay of the chain, per-op dumps
            s_ln_in.copy_(s_hidden0)
            c_sums = {}
            g_ln.replay()
            c_sums["ln"] = _sum(ln_c)
            g_qkv.replay()
            c_sums["q"], c_sums["k"], c_sums["v"] = _sum(q_c), _sum(k_c), _sum(v_c)
            g_norm.replay()
            c_sums["q2"], c_sums["k2"] = _sum(q2_c), _sum(k2_c)
            g_rope.replay()
            c_sums["qr"], c_sums["kr"] = _sum(qr_c), _sum(kr_c)
            g_attn.replay()
            c_sums["attn"] = _sum(ao_c)
            g_oproj.replay()
            c_sums["pp"] = _sum(pp_c)
            torch.cuda.synchronize()
            broken = [kk for kk in e_sums if e_sums[kk] != c_sums.get(kk)]
            conn.send(("ops_bisect", {"rank": rank, "eager": e_sums,
                                      "captured": c_sums, "broken": broken}))

        # -------- FF-M1b multi-position gate: capture+verify at p<SPAN -------
        # G2-span is GREEN (bitwise at the capture position). The serving
        # design captures PER POSITION (window/slot/rope bake per p) — prove
        # the gate extends across positions: capture 72 graphs at two more
        # positions and verify eager-vs-captured bitwise at each.
        if os.environ.get("FF_DBG_OPS", "0") == "1":
            for P2 in (96, 8):
                # warm this position's rope/mask caches + pool state
                piecewise_eager(to_dev(bundle(tok0, P2))["input_ids"],
                                to_dev(bundle(tok0, P2))["position_ids"])
                torch.cuda.synchronize()
                mp_pool = torch.cuda.graph_pool_handle()
                mp_ws = torch.cuda.Stream(device=dev)
                s2 = torch.cuda.Stream()
                hid2, res2 = s_hidden0.clone(), None
                for li in range(NL):
                    with torch.cuda.stream(s2):
                        pa, ra = segA_capture(li, hid2, res2)
                        ar(pa)
                        pb, rb = segB_capture(li, pa, ra)
                    hid2, res2 = pb, rb
                torch.cuda.current_stream().wait_stream(s2)
                torch.cuda.synchronize()
                vc_il.set_capture_mode(True)
                vc_il.set_capture_position(P2)
                with torch.cuda.stream(mp_ws):
                    face.feed.feed(**to_dev(bundle(tok0, P2)))
                m_gsA, m_gsB = [None] * NL, [None] * NL
                # root-cause-#1 pattern: layer-0 input = the s_hidden0 STATIC;
                # root-cause-#2 pattern: chain segB's accumulated residual.
                hid, res = s_hidden0, None
                for li in range(NL):
                    gA = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gA, pool=mp_pool, stream=mp_ws):
                        pA, res_out2 = segA_capture(li, hid, res)
                    m_gsA[li] = (gA, pA, res_out2)
                    gB = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gB, pool=mp_pool, stream=mp_ws):
                        pB, resB_out2 = segB_capture(li, pA, res_out2)
                    m_gsB[li] = (gB, pB, resB_out2)
                    hid, res = pB, resB_out2
                vc_il.set_capture_mode(False)
                vc_il._CAPTURE_POS[0] = None
                torch.cuda.synchronize()
                # bitwise verify at P2: eager vs captured
                _dumped["e"] = False
                b2 = to_dev(bundle(tok0, P2))
                face.feed.feed(**b2)   # eager ctx must describe THIS position
                t_e2, _ = piecewise_eager(b2["input_ids"], b2["position_ids"])
                emb2 = model.model.embed_tokens(
                    torch.tensor([tok0], dtype=torch.int64, device=dev))
                emb2 = emb2 if isinstance(emb2, torch.Tensor) else emb2.to_torch()
                s_hidden0.copy_(emb2)
                sums2 = []
                hidd, ress = s_hidden0, None
                for li in range(NL):
                    gA, pA, ro = m_gsA[li]
                    gA.replay()
                    torch.cuda.synchronize(dev)
                    if ress is None:
                        ress = ro
                    ar(pA)
                    torch.cuda.synchronize(dev)
                    sums2.append(round(float(pA.float().sum()), 5))
                    gB, pB, rbo = m_gsB[li]
                    gB.replay()
                    torch.cuda.synchronize(dev)
                    ar(pB)
                    torch.cuda.synchronize(dev)
                    sums2.append(round(float(pB.float().sum()), 5))
                    hidd, ress = pB, rbo
                final2 = from_torch(_tt(ress) + _tt(hidd))
                logits2 = model.compute_logits(final_norm(final2))
                torch.cuda.synchronize()
                t_c3 = vc_il.greedy_argmax(logits2)
                es2 = _last_sums["e"]
                fd2 = next((i for i, (a, b3) in enumerate(zip(es2 or [], sums2))
                            if a != b3), None)
                conn.send(("g2_pos", {"rank": rank, "p": P2,
                                      "tok_match": int(t_e2) == int(t_c3),
                                      "tok": int(t_c3),
                                      "sums_match": es2 == sums2,
                                      "first_div_idx": fd2}))

        # -------- G2/G3: serving-flow A/B -------------------------------------
        # The real serving flow: prefill, then decode N tokens; each decode
        # position is captured lazily at first hit (the serving flow itself),
        # reused by later requests. A/B: same prompt — eager generation vs
        # captured generation from the identical (deterministically re-run)
        # prefill state. Compare token streams + per-generation wall/token.
        prompt = [151644, 872, 198, 9707, 151645]      # 5-token stub prompt
        N_DEC = 48

        def generate(captured):
            # clean A/B: zero the KV pools per layer (generation 1's leftover
            # kv would otherwise pollute generation 2's attention window)
            for (pk, pv) in svc.views:
                pk.zero_()
                pv.zero_()
            torch.cuda.synchronize()
            toks = []
            past = 0
            # prefill = (len(prompt) - 1) T=1 steps over the prompt
            for k in range(len(prompt) - 1):
                face_step(int(prompt[k + 1]), past)
                past += 1
            tok = int(face_step(int(prompt[-1]), past))
            toks.append(tok)
            past += 1
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for k in range(N_DEC - 1):
                if captured:
                    t_c, lg_c = captured_step(past, tok)
                    if k < 3:
                        conn.send(("step_dbg", {"gen": "captured", "k": k,
                                                "past": past, "tok_in": tok,
                                                "tok_out": int(t_c),
                                                "logits_max": int(_tt(lg_c).argmax())}))
                    toks.append(int(t_c))
                else:
                    b = to_dev(bundle(tok, past))
                    t_e, lg_e = piecewise_eager(b["input_ids"], b["position_ids"])
                    if k < 3:
                        conn.send(("step_dbg", {"gen": "eager", "k": k,
                                                "past": past, "tok_in": tok,
                                                "tok_out": int(t_e),
                                                "logits_max": int(_tt(lg_e).argmax())}))
                    toks.append(int(t_e))
                past += 1
            wall_tok = (time.perf_counter() - t0) / (N_DEC - 1) * 1000
            torch.cuda.synchronize()
            return toks, round(wall_tok, 2)

        toks_e, wall_e = generate(captured=False)
        toks_c, wall_c = generate(captured=True)
        match = toks_e == toks_c
        fork_at = next((k for k, (a, b) in enumerate(zip(toks_e, toks_c))
                        if a != b), None)
        conn.send(("g2", {"match": match, "fork_at": fork_at,
                          "n_match": sum(1 for a, b in zip(toks_e, toks_c)
                                         if a == b),
                          "n_dec": len(toks_e),
                          "tokens_eager_head": toks_e[:8],
                          "tokens_captured_head": toks_c[:8]}))
        conn.send(("g3", {"captured_ms_per_step": wall_c,
                          "eager_ms_per_step": wall_e,
                          "steps": N_DEC, "span": "serving-flow", "rank": rank}))
        conn.send(("done", {"rank": rank, "foreign_stream": fs_note,
                            "weights": n_w}))

        # -------- FF-M2c: block-boundary probe (the serving p=256 abort) ------
        # The serving arm (CAPTURE=0 AND CAPTURE=1) aborts with an nccl-
        # surfaced cudaErrorIllegalAddress at the FIRST eager step whose
        # total_kv crosses the block boundary (257 = 256+1). Reproduce here
        # standalone: one face.step per position 250..258 under
        # CUDA_LAUNCH_BLOCKING=1 → the abort surfaces AT the offending python
        # line and ships as this worker's err traceback.
        import faulthandler as _fh2
        import signal as _sig2
        _fh2.register(_sig2.SIGUSR1, all_threads=True)
        if os.environ.get("FF_DBG_BD", "1") == "1":
            # per-layer forward logs: the last "IN" without "OUT" names the
            # layer/segment where the SIGABRT hits
            for _li, _lyr in enumerate(layers):
                def _mk(_o, _i):
                    def _f(*a, **k):
                        print(f"[ff-bd] rank={rank} layer {_i} IN", flush=True)
                        _r = _o(*a, **k)
                        print(f"[ff-bd] rank={rank} layer {_i} OUT", flush=True)
                        return _r
                    return _f
                _lyr.forward = _mk(_lyr.forward, _li)
            # sub-module logs for layer 0 (the abort layer): name the op
            def _wm(_tag, _obj, _fname):
                _o = getattr(_obj, _fname)
                def _f(*a, **k):
                    print(f"[ff-bd] rank={rank} {_tag} IN", flush=True)
                    _r = _o(*a, **k)
                    print(f"[ff-bd] rank={rank} {_tag} OUT", flush=True)
                    return _r
                setattr(_obj, _fname, _f)
            _l0 = layers[0]
            _att0 = _l0.self_attn
            # wrap EVERY child module of the composite attention — the inner
            # PagedAttentionIL included; the last IN without OUT names the frame
            for _n, _m in _att0.named_modules():
                if _n == "":
                    continue
                if hasattr(_m, "forward") and not isinstance(
                        getattr(_m, "forward", None), type(None)):
                    try:
                        _wm(f"L0.{_n}", _m, "forward")
                    except Exception:
                        pass
            _so = vc_il._scores_out
            def _so_f(*a, **k):
                print(f"[ff-bd] rank={rank} L0.scores IN", flush=True)
                _r = _so(*a, **k)
                print(f"[ff-bd] rank={rank} L0.scores OUT", flush=True)
                return _r
            vc_il._scores_out = _so_f
        # IO-ladder de-risk (2026-12-14): cross EVERY block boundary the
        # ladder will hit — the p=256 crossing carried the OOB abort; 512 and
        # 768 use the same shape math (used_blocks/table/gather) and must be
        # proven before the io-length ladder runs on the captured arm.
        _BD_WINDOWS = [(250, 259), (506, 515), (762, 771)]
        for (pk, pv) in svc.views:      # finiteness invariant: masked/gathered
            pk.zero_()                  # lanes must never hold arena garbage
            pv.zero_()                  # (0×NaN still poisons the matmul)
        torch.cuda.synchronize()
        for _lo, _hi in _BD_WINDOWS:
            for pb in range(_lo, _hi):
                print(f"[ff-bd] rank={rank} step past={pb} BEGIN", flush=True)
                t_b = face_step(77, pb)
                print(f"[ff-bd] rank={rank} step past={pb} END", flush=True)
                conn.send(("bd_probe", {"rank": rank, "past": pb, "tok": int(t_b)}))

        # -------- GG-M1: GENERIC decode graphs (FF_GENERIC=1) ---------------
        # ONE graph set for ALL positions (PLAN-generic-decode-graph-
        # 20261214.md): full-range rope table gathered by the device position
        # tensor; padded fixed-window scores with a device-computed mask from
        # a total_kv static; fixed-size block table. No per-position bake.
        # GATE: bitwise tokens + logits vs piecewise-eager at EVERY swept
        # position (plus max logits diff reported honestly).
        if os.environ.get("FF_GENERIC", "0") == "1":
            W = int(os.environ.get("FF_GEN_WIN", "2048"))
            MAXL = 4096
            theta = float(hf_dict.get("rope_theta", 1000000.0))
            HD = int(hf_dict.get("head_dim", 128))
            inv_freq = 1.0 / (theta ** (torch.arange(
                0, HD, 2, dtype=torch.int64, device=dev).to(torch.float32)
                / HD))
            pos_col = torch.arange(MAXL, dtype=torch.float32,
                                   device=dev)[:, None]
            g_emb = torch.cat((pos_col * inv_freq[None, :],
                               pos_col * inv_freq[None, :]), dim=-1)
            g_COS = g_emb.cos().to(torch.bfloat16)   # [MAXL, HD] — rows are
            g_SIN = g_emb.sin().to(torch.bfloat16)   # the L-ropecache formula
            NB, BS = 128, 256
            g_table = torch.arange(W // BS, dtype=torch.int32, device=dev)
            g_lanes = torch.arange(W, dtype=torch.int64, device=dev)
            g_total = torch.zeros(1, dtype=torch.int64, device=dev)
            g_slots = torch.zeros(1, dtype=torch.int64, device=dev)
            g_min = torch.full((1, 1, 1, W), -3.3895313892515355e+38,
                               dtype=torch.bfloat16, device=dev)
            g_zero = torch.zeros(1, dtype=torch.bfloat16, device=dev)
            g_pool, g_ws = torch.cuda.graph_pool_handle(), torch.cuda.Stream(device=dev)

            def g_apply(x, cos, sin):
                xt = x if isinstance(x, torch.Tensor) else x.to_torch()
                Hn = xt.shape[-1] // HD
                xh = xt.view(xt.shape[0], Hn, HD)
                x1, x2 = xh[..., :HD // 2], xh[..., HD // 2:]
                rot = torch.cat((-x2, x1), dim=-1)
                return (xh * cos + rot * sin).reshape(xt.shape).clone()

            def segA_generic(li, hidden, residual):
                layer = layers[li]
                att = layer.self_attn
                if residual is None:
                    residual = hidden
                    hidden = layer.input_layernorm(hidden)
                else:
                    hidden, residual = layer.input_layernorm(hidden, residual)
                Tn = 1
                q = att.q_proj(hidden).to_torch().clone()
                k = att.k_proj(hidden).to_torch().clone()
                v = att.v_proj(hidden).to_torch().clone()
                q_by = att.q_norm(from_torch(q.view(Tn, att.num_heads, att.head_dim)))
                k_by = att.k_norm(from_torch(k.view(Tn, att.num_kv_heads, att.head_dim)))
                q = q_by.to_torch().clone().reshape(Tn, att.q_size)
                k = k_by.to_torch().clone().reshape(Tn, att.kv_size)
                idx = s_pos.to(torch.long).reshape(-1)
                cos = g_COS.index_select(0, idx)[:, None, :]
                sin = g_SIN.index_select(0, idx)[:, None, :]
                q, k = g_apply(q, cos, sin), g_apply(k, cos, sin)
                pk, pv = svc.views[li]                # (NB, BS, KVH, D)
                b_t = (g_slots // BS).to(torch.int64)
                o_t = (g_slots % BS).to(torch.int64)
                pk[b_t, o_t] = k.view(1, att.num_kv_heads, HD)   # roped k
                pv[b_t, o_t] = v.view(1, att.num_kv_heads, HD)
                kh = pk[g_table].reshape(-1, att.num_kv_heads, HD)
                vh = pv[g_table].reshape(-1, att.num_kv_heads, HD)
                q4 = q.view(Tn, att.num_heads, HD).unsqueeze(2)   # [1, H, Tn=1, HD]
                k4 = kh.view(1, W, att.num_kv_heads, HD).transpose(1, 2)
                v4 = vh.view(1, W, att.num_kv_heads, HD).transpose(1, 2)
                nr = att.num_heads // att.num_kv_heads
                b, kvh, tt, d = k4.shape
                k4 = k4[:, :, None, :, :].expand(b, kvh, nr, tt, d) \
                    .reshape(b, kvh * nr, tt, d)
                v4 = v4[:, :, None, :, :].expand(b, kvh, nr, tt, d) \
                    .reshape(b, kvh * nr, tt, d)
                keep = g_lanes < g_total               # device mask from the
                m = torch.where(keep.view(1, 1, 1, W),
                                g_zero, g_min)         # total_kv static
                print(f"[gen] rank={rank} q{tuple(q.shape)} kh{tuple(kh.shape)} "
                      f"q4{tuple(q4.shape)} k4{tuple(k4.shape)} "
                      f"H={att.num_heads} KVH={att.num_kv_heads} HD={HD} "
                      f"qsize={att.q_size} W={W}", flush=True)
                aw = (q4 @ k4.transpose(2, 3)) * att.scaling + m
                aw = torch.nn.functional.softmax(aw, dim=-1,
                                                 dtype=torch.float32) \
                    .to(torch.bfloat16)
                out = (aw @ v4).transpose(1, 2).reshape(Tn, att.q_size)
                partial = att.o_proj.forward_partial(out.contiguous())
                return partial, residual

            # warm the exact generic chain eagerly (real ARs; new W shapes)
            with torch.cuda.stream(g_ws):
                s_hidden0.fill_(0)
                g_total.fill_(SPAN + 1); g_slots.fill_(SPAN); s_pos.fill_(SPAN)
                hidg, resg = s_hidden0, None
                for li in range(NL):
                    pA, rA = segA_generic(li, hidg, resg)
                    ar_g(pA)
                    pB, rB = segB_capture(li, pA, rA)
                    ar_g(pB)
                    hidg, resg = pB, rB
            torch.cuda.current_stream().wait_stream(g_ws)
            torch.cuda.synchronize(dev)
            vc_il.set_capture_mode(True)
            vc_il.set_capture_position(SPAN)
            # NOTE: no face.feed here — the generic chain reads NO feed ctx
            # (statics g_slots/g_table/g_total + rope tables only), so the
            # capture cannot dangle any feed-owned tensor.
            gL2 = [None] * NL
            hid, res = s_hidden0, None
            for li in range(NL):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=g_pool, stream=g_ws):
                    pA, rA = segA_generic(li, hid, res)
                    ar_g(pA)
                    pB, rB = segB_capture(li, pA, rA)
                    ar_g(pB)
                gL2[li] = (g, pA, rA, pB, rB)
                hid, res = pB, rB
            vc_il.set_capture_mode(False)
            vc_il._CAPTURE_POS[0] = None
            torch.cuda.synchronize()
            conn.send(("generic", {"rank": rank, "graphs": NL, "win": W}))

            def generic_step(p, tok):
                emb = model.model.embed_tokens(
                    torch.tensor([tok], dtype=torch.int64, device=dev))
                emb = emb if isinstance(emb, torch.Tensor) else emb.to_torch()
                s_hidden0.copy_(emb)
                g_total.fill_(p + 1)
                g_slots.fill_(p)
                s_pos.fill_(p)
                hid, res = s_hidden0, None
                sums = []
                for li in range(NL):
                    g, pA, rA, pB, rB = gL2[li]
                    g.replay()   # ARs live inside (FF-M4); no eager ARs
                    if res is None:
                        res = rA
                    torch.cuda.synchronize(dev)
                    sums.append(round(float(pA.float().sum()), 4))
                    torch.cuda.synchronize(dev)
                    hid, res = pB, rB
                    sums.append(round(float(pB.float().sum()), 4))
                final = from_torch(_tt(res) + _tt(hid))
                logits = model.compute_logits(final_norm(final))
                torch.cuda.synchronize()
                return vc_il.greedy_argmax(logits), _tt(logits), sums

            # GG-M1 GATE: bitwise position sweep vs piecewise-eager
            for (pk, pv) in svc.views:   # finiteness invariant (see BD note)
                pk.zero_()
                pv.zero_()
            torch.cuda.synchronize()
            cur = 128
            probe = 77
            results = []
            for gp in [130, 191, 256, 257, 383, 512, 641, 768, 1000, 1231,
                       1500, 1777, 2000, 2047]:
                while cur < gp:
                    face_step(probe, cur)
                    probe = (probe * 31 + 7) % 150000
                    cur += 1
                gtok = 100 + (gp % 7)
                gb = to_dev(bundle(gtok, gp))
                face.feed.feed(**gb)   # the eager ctx must describe THIS position
                _dumped["e"] = False   # force a fresh aligned eager dump here
                t_e, lg_e = piecewise_eager(gb["input_ids"], gb["position_ids"])
                torch.cuda.synchronize()
                lg_e_cpu = _tt(lg_e).float().clone()   # snapshot BEFORE the
                # generic replay (ic-arena logits views can alias + be rewritten)
                es = list(_last_sums["e"] or [])
                t_g, lg_g, cs = generic_step(gp, gtok)
                ld = float((lg_e_cpu - _tt(lg_g).float()).abs().max())
                fd = next((i for i, (a, b2) in enumerate(zip(es, cs))
                           if a != b2), None)
                results.append({"p": gp, "tok_match": int(t_e) == int(t_g),
                                "tok_e": int(t_e), "tok_g": int(t_g),
                                "logits_maxdiff": ld})
                conn.send(("gen_pos", {"rank": rank, **results[-1],
                                       "sums_match": es == cs,
                                       "first_div_idx": fd,
                                       "div_e": es[fd] if fd is not None else None,
                                       "div_c": cs[fd] if fd is not None else None}))
            allmatch = all(r["tok_match"] for r in results)
            worst = max(r["logits_maxdiff"] for r in results)
            conn.send(("gen_gate", {"rank": rank, "all_tok_match": allmatch,
                                    "worst_logits_maxdiff": worst}))

            # -------- BS-M1: BATCHED generic graphs (BS_B=2) -----------------
            # PLAN-batched-serving-shimming-20261214.md §2 — the batch dim
            # over the PROVEN GG-M1 mechanism: per-sequence contiguous pool
            # partitions (row r owns slots [r*W,(r+1)*W)), [B,…] statics,
            # per-row device mask, ONE 36-graph set replayed for the whole
            # batch. Gate: per-row parity vs the ctx-fed piecewise-eager
            # reference on identical inputs (the GG-M1 reference class).
            _BSB = int(os.environ.get("BS_B", "0"))
            if _BSB >= 2:
                BASE1 = W
                bs_pos = torch.zeros(_BSB, dtype=torch.int64, device=dev)
                bs_total = torch.zeros(_BSB, dtype=torch.int64, device=dev)
                bs_slots = torch.zeros(_BSB, dtype=torch.int64, device=dev)
                bs_ids = torch.zeros(_BSB, dtype=torch.int64, device=dev)
                bs_hidden = torch.zeros(_BSB, H, dtype=torch.bfloat16,
                                        device=dev)
                b_table = torch.zeros(_BSB, W // 256, dtype=torch.int32,
                                      device=dev)
                for _r in range(_BSB):
                    b_table[_r] = torch.arange(
                        _r * W // 256, (_r + 1) * W // 256,
                        dtype=torch.int32, device=dev)
                b_min = torch.full((_BSB, 1, 1, W), -3.3895313892515355e+38,
                                   dtype=torch.bfloat16, device=dev)
                b_zero = torch.zeros(1, dtype=torch.bfloat16,
                                     device=dev)   # scalar-broadcast (the
                # (B,1,1) view right-aligns as (1,B,1,1) → phantom batch dim)
                b_lanes = torch.arange(W, dtype=torch.int64, device=dev)
                b_pool, b_ws = torch.cuda.graph_pool_handle(), \
                    torch.cuda.Stream(device=dev)

                def segA_batch(li, hidden, residual):
                    layer = layers[li]
                    att = layer.self_attn
                    if residual is None:
                        residual = hidden
                        hidden = layer.input_layernorm(hidden)
                    else:
                        hidden, residual = layer.input_layernorm(hidden,
                                                                 residual)
                    Bn = _BSB   # capture constant — chain tensors may be
                    # _CaptureTensor wrappers during capture (no .shape)
                    q = att.q_proj(hidden).to_torch().clone()
                    k = att.k_proj(hidden).to_torch().clone()
                    v = att.v_proj(hidden).to_torch().clone()
                    q_by = att.q_norm(from_torch(
                        q.view(Bn, att.num_heads, att.head_dim)))
                    k_by = att.k_norm(from_torch(
                        k.view(Bn, att.num_kv_heads, att.head_dim)))
                    q = q_by.to_torch().clone().reshape(Bn, att.q_size)
                    k = k_by.to_torch().clone().reshape(Bn, att.kv_size)
                    idx = bs_pos.to(torch.long)
                    cos = g_COS.index_select(0, idx)[:, None, :]
                    sin = g_SIN.index_select(0, idx)[:, None, :]
                    q, k = g_apply(q, cos, sin), g_apply(k, cos, sin)
                    pk, pv = svc.views[li]
                    b_t = (bs_slots // 256).to(torch.long)
                    o_t = (bs_slots % 256).to(torch.long)
                    pk[b_t, o_t] = k.view(Bn, att.num_kv_heads, att.head_dim)
                    pv[b_t, o_t] = v.view(Bn, att.num_kv_heads, att.head_dim)
                    kh = pk[b_table].reshape(Bn, W, att.num_kv_heads,
                                             att.head_dim)
                    vh = pv[b_table].reshape(Bn, W, att.num_kv_heads,
                                             att.head_dim)
                    q4 = q.view(Bn, att.num_heads, 1, att.head_dim)
                    k4 = kh.permute(0, 2, 1, 3).unsqueeze(2)
                    v4 = vh.permute(0, 2, 1, 3).unsqueeze(2)
                    nr = att.num_heads // att.num_kv_heads
                    b_, kvh, one_, w_, d_ = k4.shape
                    k4 = k4.expand(b_, kvh, nr, w_, d_) \
                        .reshape(b_, kvh * nr, w_, d_)
                    v4 = v4.expand(b_, kvh, nr, w_, d_) \
                        .reshape(b_, kvh * nr, w_, d_)
                    keep = b_lanes[None, :] < bs_total[:, None]
                    m = torch.where(keep.view(Bn, 1, 1, W),
                                    b_zero, b_min)
                    aw = (q4 @ k4.transpose(2, 3)) * att.scaling + m
                    aw = torch.nn.functional.softmax(aw, dim=-1,
                                                     dtype=torch.float32) \
                        .to(torch.bfloat16)
                    out = (aw @ v4).transpose(1, 2).reshape(Bn, att.q_size)
                    partial = att.o_proj.forward_partial(out.contiguous())
                    return partial, residual

                # warm the exact batched chain eagerly (both rows in their
                # own partitions: row0 slots 128, row1 slots BASE1+128)
                with torch.cuda.stream(b_ws):
                    bs_hidden.zero_()
                    bs_pos.fill_(128)
                    bs_slots[0] = 128
                    bs_slots[1] = BASE1 + 128
                    bs_total.fill_(129)
                    hidg, resg = bs_hidden, None
                    for li in range(NL):
                        pA, rA = segA_batch(li, hidg, resg)
                        ar_g(pA)
                        pB, rB = segB_capture(li, pA, rA)
                        ar_g(pB)
                        hidg, resg = pB, rB
                torch.cuda.current_stream().wait_stream(b_ws)
                torch.cuda.synchronize(dev)
                vc_il.set_capture_mode(True)
                vc_il.set_capture_position(128)
                bG = []
                hid, res = bs_hidden, None
                for li in range(NL):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=b_pool, stream=b_ws):
                        pA, resA = segA_batch(li, hid, res)
                        ar_g(pA)
                        pB, resB = segB_capture(li, pA, resA)
                        ar_g(pB)
                    bG.append((g, pA, resA, pB, resB))
                    hid, res = pB, resB
                vc_il.set_capture_mode(False)
                vc_il._CAPTURE_POS[0] = None
                torch.cuda.synchronize(dev)
                conn.send(("bs_capture", {"rank": rank, "graphs": NL}))

                def batched_step(rows):
                    for i, (p, tk) in enumerate(rows):
                        bs_ids[i] = tk
                        bs_pos[i] = p
                        bs_total[i] = p + 1
                        bs_slots[i] = i * W + p
                    emb = model.model.embed_tokens(bs_ids)   # [B, H]
                    bs_hidden.copy_(emb if isinstance(emb, torch.Tensor)
                                    else emb.to_torch())
                    hid, res = bs_hidden, None
                    for li in range(NL):
                        g, pA, resA, pB, resB = bG[li]
                        g.replay()
                        hid, res = pB, resB
                    final = from_torch(_tt(res) + _tt(hid))
                    logits = model.compute_logits(final_norm(final))
                    torch.cuda.synchronize()
                    trows = _tt(logits).argmax(-1).tolist()   # [B]
                    return trows, _tt(logits).clone()

                def bundle_shift(tok, past, base):
                    b = bundle(tok, past)
                    bs = 256
                    used = (base + past + 1 + bs - 1) // bs
                    b["slot_mapping"] = torch.tensor([base + past],
                                                     dtype=torch.int64)
                    b["block_tables"] = torch.tensor(
                        [list(range(used))], dtype=torch.int32)
                    return b

                # BS gate: two DIFFERENT sequences — row0 p=130 (region 0),
                # row1 p=383 (region 1, shifted walk). References = ctx-fed
                # piecewise-eager per row (identical pool state both paths).
                for pk2, pv2 in svc.views:      # finiteness invariant
                    pk2.zero_(); pv2.zero_()
                torch.cuda.synchronize(dev)
                t0g, t1g = 71, 77
                cur = 128
                while cur < 130:
                    face_step(t0g, cur)
                    t0g = (t0g * 31 + 7) % 150000
                    cur += 1
                face_step(t0g, 130)
                b0 = to_dev(bundle(t0g, 130))
                face.feed.feed(**b0)
                t_e0, lg_e0 = piecewise_eager(b0["input_ids"],
                                              b0["position_ids"])
                lg0 = _tt(lg_e0).float().clone()
                torch.cuda.synchronize()
                cur = 0
                while cur < 383:
                    face.step(**bundle_shift(t1g, cur, BASE1))
                    t1g = (t1g * 31 + 7) % 150000
                    cur += 1
                face.step(**bundle_shift(t1g, 383, BASE1))
                b1 = to_dev(bundle_shift(t1g, 383, BASE1))
                face.feed.feed(**b1)
                t_e1, lg_e1 = piecewise_eager(b1["input_ids"],
                                              b1["position_ids"])
                lg1 = _tt(lg_e1).float().clone()
                torch.cuda.synchronize()
                t_g, lg_g = batched_step([(130, t0g), (383, t1g)])
                ld0 = float((lg0 - lg_g[0].float()).abs().max())
                ld1 = float((lg1 - lg_g[1].float()).abs().max())
                m0 = int(t_e0) == int(t_g[0])
                m1 = int(t_e1) == int(t_g[1])
                conn.send(("bs_rows", {"rank": rank,
                    "row0": {"p": 130, "tok_match": m0, "tok_e": int(t_e0),
                             "tok_g": int(t_g[0]), "logits_maxdiff": ld0},
                    "row1": {"p": 383, "tok_match": m1, "tok_e": int(t_e1),
                             "tok_g": int(t_g[1]), "logits_maxdiff": ld1}}))
                conn.send(("bs_gate", {"rank": rank,
                                       "all_tok_match": m0 and m1}))
    except BaseException:
        import traceback
        try:
            conn.send(("err", traceback.format_exc()))
        except Exception:
            pass
        raise


def main():
    cards = [int(x) for x in
             os.environ.get("BS_CARDS", "0,1,2,3").split(",")]
    ctx = mp.get_context("spawn")
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    pcs, ps = [], []
    for r in range(4):
        pc, cc = ctx.Pipe(duplex=True)
        p = ctx.Process(target=worker, args=(r, port, cc, cards), daemon=True)
        p.start(); pcs.append(pc); ps.append(p)
    for p in ps:
        p.join(900)
    for r in range(4):
        while pcs[r].poll(2):
            try:
                m = pcs[r].recv()
                print(f"rank {r}: {json.dumps(m) if not isinstance(m, str) else m}",
                      flush=True)
            except Exception:
                break
        print(f"rank {r} exitcode={ps[r].exitcode}", flush=True)


if __name__ == "__main__":
    main()
