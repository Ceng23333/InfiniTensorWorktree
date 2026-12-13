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
S = f"{W}/shim-v3"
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
        svc = m8.M8PagedKV(None, hf_cfg.num_hidden_layers)
        svc.bind_shim_pool(num_blocks, block_size,
                           hf_cfg.num_key_value_heads // 4, hf_cfg.head_dim,
                           card, backend="torch")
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

        def piecewise_eager(ids_t, positions_t):
            hidden = model.model.embed_tokens(ids_t)
            residual = None
            for li in range(NL):
                p, residual = segA_li(li, hidden, residual, positions_t)
                ar(p)
                p, residual = segB_li(li, p, residual)
                hidden = p
                ar(p)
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
            cur = 5
            probe = 11
            while cur < ttot:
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
        # static inputs: layer-0 hidden buffer + positions
        H = int(hf_dict["hidden_size"])
        s_hidden0 = torch.zeros(1, H, dtype=torch.bfloat16, device=dev)
        s_pos = torch.zeros(1, dtype=torch.int64, device=dev)

        def segA_capture(li, hidden, residual):
            return segA_li(li, hidden, residual, s_pos)

        def segB_capture(li, partial, residual):
            return segB_li(li, partial, residual)

        # warmup the exact captured chains on a side stream (executes; the
        # pool append is idempotent-in-value for a fixed input)
        s = torch.cuda.Stream()
        hid = s_hidden0.clone()
        res = None
        for li in range(NL):
            with torch.cuda.stream(s):
                p, res = segA_capture(li, hid, res)
                ar(p)
                p, res = segB_capture(li, p, res)
            hid = p
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        vc_il.set_capture_mode(True)   # captured regions go wrapper-free

        gsA, gsB = [None] * NL, [None] * NL
        hid, res = s_hidden0.clone(), None
        # capture bakes ADDRESSES, not values: no ARs during capture (they
        # entangle streams — cudaErrorStreamCaptureImplicit); the eager ARs
        # happen at REPLAY time between gA.replay() and gB.replay().
        for li in range(NL):
            gA = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gA):
                pA, res_out = segA_capture(li, hid, res)
            gsA[li] = (gA, pA, res_out)
            gB = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gB):
                pB, res_out = segB_capture(li, pA, res)
            gsB[li] = (gB, pB, res_out)
            hid, res = pB, res_out
        vc_il.set_capture_mode(False)  # eager reference runs on the real path
        torch.cuda.synchronize()
        # the final norm+logits stays EAGER (reads graph-pool tensors)
        conn.send(("captured", {"rank": rank, "graphs": 2 * NL}))

        def captured_step(tok):
            s_hidden0.copy_(model.model.embed_tokens(
                torch.tensor([tok], dtype=torch.int64, device=dev)))
            s_pos.copy_(torch.tensor([SPAN], dtype=torch.int64, device=dev))
            hid = s_hidden0
            res = None
            for li in range(NL):
                gA, pA, res_out = gsA[li]
                gA.replay()
                if res is None:
                    res = res_out
                ar(pA)
                gB, pB, res_out = gsB[li]
                gB.replay()
                hid, res = pB, res_out
            final = from_torch(res + hid)
            logits = model.compute_logits(final_norm(final))
            torch.cuda.synchronize()
            return vc_il.greedy_argmax(logits), logits.to_torch()

        def eager_step(tok):
            b = to_dev(bundle(tok, SPAN))
            return piecewise_eager(b["input_ids"], b["position_ids"])

        # -------- G2: parity captured vs eager (bitwise logits) --------------
        g2 = []
        for trial in range(3):
            tok = 900 + trial
            t_c, lg_c = captured_step(tok)
            t_e, lg_e = eager_step(tok)
            bit = bool(torch.equal(lg_c, lg_e))
            g2.append((trial, int(t_c), int(t_e), t_c == t_e, bit))
        conn.send(("g2", g2))

        # -------- G3: timing -------------------------------------------------
        tok = 1000
        for _ in range(3):
            captured_step(tok)
            eager_step(tok)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N_GEN):
            captured_step(tok)
        torch.cuda.synchronize()
        cap_ms = (time.perf_counter() - t0) / N_GEN * 1000
        t0 = time.perf_counter()
        for _ in range(N_GEN):
            eager_step(tok)
        torch.cuda.synchronize()
        eag_ms = (time.perf_counter() - t0) / N_GEN * 1000
        conn.send(("g3", {"captured_ms_per_step": round(cap_ms, 3),
                          "eager_ms_per_step": round(eag_ms, 3),
                          "steps": N_GEN, "span": SPAN, "rank": rank}))
        conn.send(("done", {"rank": rank, "foreign_stream": fs_note,
                            "weights": n_w}))
    except BaseException:
        import traceback
        try:
            conn.send(("err", traceback.format_exc()))
        except Exception:
            pass
        raise


def main():
    cards = [0, 1, 2, 3]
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
