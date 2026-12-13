#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""M9CP observe probe — one-shot CP timing harness (AutoHelix metric source).

Workload == the EVALSCOPE arm-CP fiducial whose decode p50 (41.84 ms/tok) is
the campaign baseline: 10 sequential requests, ~63-token prompts (626-token
ensemble), 128 `dec.step()` calls per request, per-request ms/tok = decode
wall / steps (identical accounting to tests/eval_8b_server_paged.py), metric
= p50 of the 10 per-request values. m9cap_perf-style timing (host wall around
the decode loop; each step self-syncs).

Calls the VENDORED CapturedPagedDecoder.step() verbatim — lever edits to
vendored_vllm/m9_captured_paged.py are always exercised. Phase diagnostics
are instance-level monkeypatch timers around the hooks step() calls
(_eager_attn, _run, svc.begin_request/commit); nothing in the vendored files
is modified by this probe.

Stdout contract:
  ##autohelix[cp_decode_ms_tok=<p50>]      REQUIRED (metrics[].values)
  diag_* lines                              optional, NOT gated
  READY at the end; exit 0 only if the required line was emitted.

Also writes profile/autohelix_request.json — ranked per-phase cost of ONE
decode step (the lever-evidence file). When profile/m9cp_attribution.json
exists (V-trace vertex output), each ranked entry carries the HOST/DEVICE/
SYNC attribution split; entries without it are marked provisional.

Env: M9CP_TRACE=1 marks the run as tracer-wrapped (diagnostic; the trace
window is isolated after the last hcGraphInstantiate, M7 method).
"""
import argparse
import json
import os
import statistics
import sys
import time
import traceback

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")

import torch  # vendor bridge tier
import torch.nn.functional as _F

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(1, os.path.join(WORKTREE, "tests"))
OUT_DIR = os.path.join(WORKTREE, "artifacts", "m9")
PROFILE_DIR = os.path.join(WORKTREE, "profile")
DEV_IDX = 0

N_REQ = 10
N_STEPS = 128
PROMPT_TOKS = 63          # ~62.6 fiducial mean input length
WARMUP_STEPS = 4

# known-failed levers (yaml memory.known_failed_levers) — never ranked
KNOWN_FAILED = {
    "capture-padded-attention": "F-M9-5 vendor GEMM N-sensitivity",
    "in-graph-kv-append": "F-L4b in-graph dynamic writes corrupt",
    "reorder-proj-across-layers": "L3 contract: proj_li follows mlp_{li-1}",
}


def log(*a):
    print("[m9cp]", *a, flush=True)


def build_prompts(tok):
    """10 distinct ~63-token prompts (fiducial shape; text content is
    timing-irrelevant, distinct text avoids degenerate reuse)."""
    pool = [
        "A bakery sold 45 muffins in the morning and half as many in the "
        "afternoon, then baked 60 more for the evening shift; how many "
        "muffins did the bakery have by nightfall?",
        "Tom reads 20 pages on weekdays and 35 pages on each weekend day; "
        "if he starts a 300 page book on Monday, on which day does he "
        "finish reading the whole book?",
        "A train travels 80 kilometers every hour for 3 hours, then slows "
        "to 60 kilometers per hour for 2 more hours; what total distance "
        "did the train cover on this trip?",
        "Sara bought 3 boxes of pens with 12 pens each and gave 7 pens to "
        "her classmates; how many pens does Sara still keep for herself?",
        "A gardener plants 5 rows of 8 tulips and 3 rows of 12 daisies, "
        "then loses a quarter of the tulips to frost; how many flowers "
        "remain growing in the garden?",
        "A cyclist rides 25 kilometers before lunch and twice that "
        "distance after lunch, then repairs the bike for one hour; what "
        "distance did the cyclist ride in total that day?",
        "A store had 120 apples and sold 15 apples each hour for 6 hours, "
        "then received a delivery of 50 more apples; how many apples does "
        "the store now have?",
        "John practices piano 30 minutes each morning and 45 minutes each "
        "evening; how many minutes does he practice over a full week of "
        "seven days?",
        "A printer produces 18 pages per minute for 10 minutes, then 12 "
        "pages per minute for 5 minutes; how many pages did it print in "
        "total across both runs?",
        "A farmer collects 90 eggs on Friday and 130 eggs on Saturday, "
        "then packs them into cartons of a dozen; how many full cartons "
        "result?",
    ]
    filler = ("The quick brown fox jumps over the lazy dog near the river "
              "bank while the wind rises before dusk. ")
    fid = tok(filler)["input_ids"]
    prompts = []
    for q in pool:
        ids = tok(q)["input_ids"]
        while len(ids) < PROMPT_TOKS:
            ids = ids + fid
        prompts.append(ids[:PROMPT_TOKS])
    assert all(len(p) == PROMPT_TOKS for p in prompts)
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "M8_MODEL", "/private/zenghua/Qwen3-8B"))
    ap.add_argument("--syncprobe", action="store_true",
                    help="decompose per-step syncs: count python-visible "
                         "sync_stream/cuda.synchronize calls over a short "
                         "decode; run under hcTracer for the full count")
    ap.add_argument("--syncprobe2", action="store_true",
                    help="localize per-step syncs: count sync_stream calls "
                         "inside each segment class during _run vs residual")
    ap.add_argument("--syncprobe3", action="store_true",
                    help="variant isolation: syncs/step with pool appends, "
                         "attn_out ic-view write, and argmax each skipped")
    args = ap.parse_args()

    t_build0 = time.perf_counter()
    import m8_vllm_paged as m8
    from m9_captured_paged import CapturedPagedDecoder
    mp, ms, svc, tok, cfg, engine = m8.build_all(
        args.model, pool_source=m8.POOL_SRC)
    dec = CapturedPagedDecoder(mp, svc, device_index=DEV_IDX)
    dec.capture()
    torch.cuda.synchronize()
    log(f"model+capture ready in {time.perf_counter()-t_build0:.1f}s "
        f"(partial={dec.partial}, segments={len(dec.capture_names())})")

    if args.syncprobe:
        # Sync decomposition probe (diagnostic only): count PYTHON-visible
        # sync_stream / torch.cuda.synchronize calls over N decode steps.
        # Under hcTracer the trace yields the TOTAL hcStreamSynchronize count;
        # total - python-visible = ic-runtime-internal syncs (vendor floor).
        N_STEPS_PROBE = 30
        cnt = {"py_sync_stream": 0, "py_torch_sync": 0}
        orig_ss = dec._ctx.sync_stream

        def counting_ss(*a, **k):
            cnt["py_sync_stream"] += 1
            return orig_ss(*a, **k)

        dec._ctx.sync_stream = counting_ss
        orig_tsync = torch.cuda.synchronize

        def counting_tsync(*a, **k):
            cnt["py_torch_sync"] += 1
            return orig_tsync(*a, **k)

        torch.cuda.synchronize = counting_tsync
        ids0 = build_prompts(tok)[0][:16]
        svc.register("m9cp-syncprobe")
        nxt = m8.greedy_step(mp, svc, "m9cp-syncprobe",
                             torch.tensor(ids0, dtype=torch.int64), 0)
        nxt_i = int(nxt.argmax(-1))
        t0 = time.perf_counter()
        for _ in range(N_STEPS_PROBE):
            lg = dec.step("m9cp-syncprobe", nxt_i)
            nxt_i = int(lg.argmax(-1))
        wall = time.perf_counter() - t0
        torch.cuda.synchronize = orig_tsync
        svc.release("m9cp-syncprobe")
        print(f"diag_probe_steps={N_STEPS_PROBE}", flush=True)
        print(f"diag_py_sync_stream_calls={cnt['py_sync_stream']}", flush=True)
        print(f"diag_py_torch_sync_calls={cnt['py_torch_sync']}", flush=True)
        print(f"diag_probe_step_wall_ms={wall / N_STEPS_PROBE * 1e3:.2f}",
              flush=True)
        print("READY", flush=True)
        return 0

    if args.syncprobe3:
        # Variant isolation: which eager-stitch write sites carry the sync
        # storm? For each variant, run 10 real dec.steps with ONE write class
        # redirected to plain torch targets (math corrupted — sync counting
        # only; real lever designs restore exact behavior).
        N_STEPS_PROBE = 10
        cnt = {"sync": 0}
        orig_ss = dec._ctx.sync_stream

        def counting_ss(*a, **k):
            cnt["sync"] += 1
            return orig_ss(*a, **k)

        dec._ctx.sync_stream = counting_ss
        orig_attn = dec._eager_attn
        ids0 = build_prompts(tok)[0][:16]

        def batch(req, tag):
            cnt["sync"] = 0
            t0 = time.perf_counter()
            nxt = m8.greedy_step(mp, svc, req,
                                 torch.tensor(ids0, dtype=torch.int64), 0)
            nxt_i = int(nxt.argmax(-1))
            for _ in range(N_STEPS_PROBE):
                lg = dec.step(req, nxt_i)
                nxt_i = int(lg.argmax(-1))
            wall = time.perf_counter() - t0
            s = cnt["sync"] / N_STEPS_PROBE
            print(f"diag_variant[{tag}] syncs_per_step={s:.1f} "
                  f"wall_ms_per_step={wall / N_STEPS_PROBE * 1e3:.2f}",
                  flush=True)
            return s

        svc.register("m9cp-sp3")
        batch("m9cp-sp3", "baseline")
        # variant A: pool appends skipped
        def attn_no_append(li):
            svc2 = dec.svc
            ctx = svc2.step_ctx
            t1 = ctx["t0"] + 1
            table = ctx["table"]
            n = len(table)
            dec._tbl_t[:n].copy_(torch.tensor(table, dtype=torch.int64))
            idx = dec._tbl_t[:n]
            pk, pv = svc2.layer_views(li)
            kh = torch.index_select(pk, 0, idx).reshape(-1, dec.KV, dec.HD)[:t1]
            vh = torch.index_select(pv, 0, idx).reshape(-1, dec.KV, dec.HD)[:t1]
            qs = dec.q_rope_t[li].view(1, 1, dec.H, dec.HD).transpose(1, 2)
            kr = kh.view(1, t1, dec.KV, dec.HD).transpose(1, 2)[:, :, None] \
                .expand(1, dec.KV, dec.H // dec.KV, t1, dec.HD) \
                .reshape(1, dec.H, t1, dec.HD)
            vr = vh.view(1, t1, dec.KV, dec.HD).transpose(1, 2)[:, :, None] \
                .expand(1, dec.KV, dec.H // dec.KV, t1, dec.HD) \
                .reshape(1, dec.H, t1, dec.HD)
            sc = torch.matmul(qs, kr.transpose(2, 3)) * dec.scale
            p = _F.softmax(sc, dim=-1, dtype=torch.float32).to(qs.dtype)
            ao = torch.matmul(p, vr)
            dec.attn_out_t[li].copy_(ao.reshape(1, dec.H * dec.HD))
        dec._eager_attn = attn_no_append
        batch("m9cp-sp3", "no_append")
        # variant B: attn_out written twice (isolates the ic-view copy_ cost)
        dummy_out = [torch.zeros(1, dec.H * dec.HD, dtype=torch.bfloat16,
                                 device=dec.torch_dev) for _ in range(dec.L)]
        def attn_double_out(li):
            orig_attn(li)
            dec.attn_out_t[li].copy_(dummy_out[li])
        dec._eager_attn = attn_double_out
        batch("m9cp-sp3", "double_attn_out")
        # variant C: attn_out written to a plain torch target (no ic view)
        def attn_torch_out(li):
            svc2 = dec.svc
            ctx = svc2.step_ctx
            t1 = ctx["t0"] + 1
            table = ctx["table"]
            n = len(table)
            dec._tbl_t[:n].copy_(torch.tensor(table, dtype=torch.int64))
            idx = dec._tbl_t[:n]
            pk, pv = svc2.layer_views(li)
            b, o = ctx["slots"][0]
            pk[b, o] = dec.k_rope_t[li].view(1, dec.KV, dec.HD)[0]
            pv[b, o] = dec.v2_t[li].view(1, dec.KV, dec.HD)[0]
            kh = torch.index_select(pk, 0, idx).reshape(-1, dec.KV, dec.HD)[:t1]
            vh = torch.index_select(pv, 0, idx).reshape(-1, dec.KV, dec.HD)[:t1]
            qs = dec.q_rope_t[li].view(1, 1, dec.H, dec.HD).transpose(1, 2)
            kr = kh.view(1, t1, dec.KV, dec.HD).transpose(1, 2)[:, :, None] \
                .expand(1, dec.KV, dec.H // dec.KV, t1, dec.HD) \
                .reshape(1, dec.H, t1, dec.HD)
            vr = vh.view(1, t1, dec.KV, dec.HD).transpose(1, 2)[:, :, None] \
                .expand(1, dec.KV, dec.H // dec.KV, t1, dec.HD) \
                .reshape(1, dec.H, t1, dec.HD)
            sc = torch.matmul(qs, kr.transpose(2, 3)) * dec.scale
            p = _F.softmax(sc, dim=-1, dtype=torch.float32).to(qs.dtype)
            ao = torch.matmul(p, vr)
            dummy_out[li].copy_(ao.reshape(1, dec.H * dec.HD))
        dec._eager_attn = attn_torch_out
        batch("m9cp-sp3", "no_attnout_ic_write")
        # variant D: argmax kept on device (no int() D2H per step)
        dec._eager_attn = orig_attn
        cnt["sync"] = 0
        t0 = time.perf_counter()
        nxt = m8.greedy_step(mp, svc, "m9cp-sp3",
                             torch.tensor(ids0, dtype=torch.int64), 0)
        nxt_i = int(nxt.argmax(-1))
        for _ in range(N_STEPS_PROBE):
            lg = dec.step("m9cp-sp3", nxt_i)
            nxt_i = lg.argmax(-1).view(1)[0]
        wall = time.perf_counter() - t0
        print(f"diag_variant[no_argmax_d2h] syncs_per_step="
              f"{cnt['sync'] / N_STEPS_PROBE:.1f} "
              f"wall_ms_per_step={wall / N_STEPS_PROBE * 1e3:.2f}", flush=True)
        dec._ctx.sync_stream = orig_ss
        svc.release("m9cp-sp3")
        print("READY", flush=True)
        return 0

    if args.syncprobe2:
        # Localize sync_stream calls per segment class + residual (eager
        # attention, staging, step boundary). Diagnostic only.
        N_STEPS_PROBE = 10
        cnt = {"sync": 0}
        orig_ss = dec._ctx.sync_stream

        def counting_ss(*a, **k):
            cnt["sync"] += 1
            return orig_ss(*a, **k)

        dec._ctx.sync_stream = counting_ss
        per_kind = {}
        orig_run = dec._run

        def counting_run(name):
            kind = name.rsplit("_", 1)[0] if name[-1].isdigit() else name
            before = cnt["sync"]
            t0 = time.perf_counter()
            orig_run(name)
            dt = time.perf_counter() - t0
            e = per_kind.setdefault(kind, {"syncs": 0, "calls": 0, "ms": 0.0})
            e["syncs"] += cnt["sync"] - before
            e["calls"] += 1
            e["ms"] += (time.perf_counter() - t0) * 1e3

        dec._run = counting_run
        ids0 = build_prompts(tok)[0][:16]
        svc.register("m9cp-sp2")
        nxt = m8.greedy_step(mp, svc, "m9cp-sp2",
                             torch.tensor(ids0, dtype=torch.int64), 0)
        nxt_i = int(nxt.argmax(-1))
        t0 = time.perf_counter()
        for _ in range(N_STEPS_PROBE):
            outside_before = cnt["sync"]
            lg = dec.step("m9cp-sp2", nxt_i)
            nxt_i = int(lg.argmax(-1))
        wall = time.perf_counter() - t0
        in_run = sum(e["syncs"] for e in per_kind.values())
        svc.release("m9cp-sp2")
        print(f"diag_probe_steps={N_STEPS_PROBE}", flush=True)
        print(f"diag_total_syncs={cnt['sync']} in_run={in_run} "
              f"outside_run={cnt['sync'] - in_run}", flush=True)
        for k, e in sorted(per_kind.items()):
            print(f"diag_seg_sync[{k}] syncs={e['syncs']} calls={e['calls']} "
                  f"ms={e['ms']:.1f} ({e['ms']/N_STEPS_PROBE:.2f}/step)",
                  flush=True)
        print(f"diag_probe_step_wall_ms={wall / N_STEPS_PROBE * 1e3:.2f}",
              flush=True)
        print("READY", flush=True)
        return 0

    # ---------------- instrumentation (instance-level; no source edits) ---
    T = {"attn": 0.0, "run_ic": 0.0, "run_torch": 0.0, "adm": 0.0}
    C = {"attn": 0, "run_ic": 0, "run_torch": 0, "adm": 0}

    orig_attn = dec._eager_attn

    def timed_attn(li):
        t0 = time.perf_counter()
        orig_attn(li)
        T["attn"] += time.perf_counter() - t0
        C["attn"] += 1

    dec._eager_attn = timed_attn

    orig_run = dec._run

    def timed_run(name):
        ic = dec.coord.get(name).__class__.__name__ == "IcSegment"
        t0 = time.perf_counter()
        orig_run(name)
        dt = time.perf_counter() - t0
        if ic:
            T["run_ic"] += dt
            C["run_ic"] += 1
        else:
            T["run_torch"] += dt
            C["run_torch"] += 1

    dec._run = timed_run

    orig_begin = svc.begin_request
    orig_commit = svc.commit

    def timed_begin(req, n):
        t0 = time.perf_counter()
        orig_begin(req, n)
        T["adm"] += time.perf_counter() - t0
        C["adm"] += 1

    def timed_commit(req, n):
        t0 = time.perf_counter()
        orig_commit(req, n)
        T["adm"] += time.perf_counter() - t0
        C["adm"] += 1

    svc.begin_request = timed_begin
    svc.commit = timed_commit

    # ---------------- warmup request (replay + allocator steady state) ----
    prompts = build_prompts(tok)
    ids0 = prompts[0]
    svc.register("m9cp-warm")
    nxt = m8.greedy_step(mp, svc, "m9cp-warm",
                         torch.tensor(ids0[:16], dtype=torch.int64), 0)
    nxt_i = int(nxt.argmax(-1))
    for _ in range(WARMUP_STEPS):
        lg = dec.step("m9cp-warm", nxt_i)
        nxt_i = int(lg.argmax(-1))
    svc.release("m9cp-warm")
    torch.cuda.synchronize()
    log("warmup done")

    # ---------------- fiducial workload: 10 sequential requests -----------
    per_req_ms_tok = []
    per_step_walls = []
    blocks_per_req = []
    last_table = None
    trace_mode = os.environ.get("M9CP_TRACE", "0") == "1"
    for r, ids in enumerate(prompts):
        req = f"m9cp-r{r}"
        svc.register(req)
        nxt = m8.greedy_step(mp, svc, req,
                             torch.tensor(ids, dtype=torch.int64), 0)
        torch.cuda.synchronize()
        nxt_i = int(nxt.argmax(-1))
        t0 = time.perf_counter()
        for _step in range(N_STEPS):
            ts = time.perf_counter()
            lg = dec.step(req, nxt_i)
            per_step_walls.append(time.perf_counter() - ts)
            nxt_i = int(lg.argmax(-1))
        wall = time.perf_counter() - t0
        last_table = list(svc.tables[req])
        blocks_per_req.append(len(last_table))
        svc.release(req)
        ms_tok = wall / N_STEPS * 1e3
        per_req_ms_tok.append(round(ms_tok, 4))
        log(f"req {r}: decode {ms_tok:.2f} ms/tok ({N_STEPS} steps, "
            f"wall {wall:.2f}s)")
    p50 = sorted(per_req_ms_tok)[len(per_req_ms_tok) // 2]
    total_steps = len(per_step_walls)

    # ---------------- diagnostics ----------------------------------------
    steps_f = float(total_steps)
    attn_ms = T["attn"] / steps_f * 1e3
    replay_ic_ms = T["run_ic"] / steps_f * 1e3
    replay_torch_ms = T["run_torch"] / steps_f * 1e3
    admission_ms = T["adm"] / steps_f * 1e3
    mean_step_ms = statistics.mean(per_step_walls) * 1e3
    residual_ms = mean_step_ms - attn_ms - replay_ic_ms - replay_torch_ms \
        - admission_ms  # staging + queued-drain + sync; attributed by V-trace

    # isolated microbench (prof6 style): append vs gather device-copy cost,
    # layer 0, last request's table — diagnostic only, never gated
    diag_append_ms = diag_gather_ms = diag_sync_floor_ms = None
    occupancy = None
    try:
        assert last_table, "no request table survived the workload"
        pk, pv = svc.layer_views(0)
        k_row = dec.k_rope_t[0].view(1, dec.KV, dec.HD)[0]
        v_row = dec.v2_t[0].view(1, dec.KV, dec.HD)[0]
        b, o = last_table[-1], 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(40):
            pk[b, o] = k_row
            pv[b, o] = v_row
        torch.cuda.synchronize()
        diag_append_ms = round((time.perf_counter() - t0) / 40 * 1e3, 4)
        idx = dec._tbl_t[:len(last_table)].clone()
        idx.copy_(torch.tensor(last_table, dtype=torch.int64,
                               device=idx.device))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(40):
            kh = torch.index_select(pk, 0, idx)
            vh = torch.index_select(pv, 0, idx)
        torch.cuda.synchronize()
        diag_gather_ms = round((time.perf_counter() - t0) / 40 * 1e3, 4)
        del kh, vh
        t0 = time.perf_counter()
        for _ in range(20):
            dec._ctx.sync_stream()
            torch.cuda.synchronize()
        diag_sync_floor_ms = round((time.perf_counter() - t0) / 20 * 1e3, 4)
        occupancy = {"blocks_per_request_mean": round(
            statistics.mean(blocks_per_req), 2),
            "block_size": svc.block_size,
            "free_blocks": svc.stats()["free"]}
    except Exception as e:  # diagnostics must never kill the metric
        log(f"microbench skipped: {e!r}")

    # required metric line first
    print(f"##autohelix[cp_decode_ms_tok={p50}]", flush=True)
    print(f"diag_attn_eager_ms={attn_ms:.3f}", flush=True)
    print(f"diag_append_ms={diag_append_ms}", flush=True)
    print(f"diag_gather_ms={diag_gather_ms}", flush=True)
    print(f"diag_sync_ms={diag_sync_floor_ms}", flush=True)
    print(f"diag_replay_ms={replay_ic_ms + replay_torch_ms:.3f}", flush=True)
    print(f"diag_replay_ic_ms={replay_ic_ms:.3f}", flush=True)
    print(f"diag_replay_torch_ms={replay_torch_ms:.3f}", flush=True)
    print(f"diag_admission_ms={admission_ms:.3f}", flush=True)
    print(f"diag_residual_ms={residual_ms:.3f}", flush=True)
    print(f"diag_step_wall_p50_ms={statistics.median(per_step_walls)*1e3:.3f}",
          flush=True)
    if occupancy:
        print(f"diag_occupancy={json.dumps(occupancy)}", flush=True)

    # ---------------- profile/autohelix_request.json ----------------------
    phases = {
        "attn_eager": {"ms_per_tok": round(attn_ms, 3),
                       "calls_per_tok": C["attn"] / steps_f,
                       "note": "eager KV append + gather + scores per layer"},
        "replay_ic": {"ms_per_tok": round(replay_ic_ms, 3),
                      "calls_per_tok": C["run_ic"] / steps_f,
                      "note": "ic segment replays (proj/o/mlpa/mlpb)"},
        "replay_torch": {"ms_per_tok": round(replay_torch_ms, 3),
                         "calls_per_tok": C["run_torch"] / steps_f,
                         "note": "torch graph replays (ln1/pre_attn/ln2/act/lnf/lmh)"},
        "admission": {"ms_per_tok": round(admission_ms, 3),
                      "calls_per_tok": C["adm"] / steps_f,
                      "note": "begin_request+commit host block management"},
        "residual": {"ms_per_tok": round(residual_ms, 3),
                     "note": "step wall minus measured phases: staging+sync+"
                             "queued drain; HOST/DEVICE/SYNC split only via "
                             "V-trace attribution"},
    }
    attribution = None
    attr_path = os.path.join(PROFILE_DIR, "m9cp_attribution.json")
    if os.path.exists(attr_path):
        try:
            attribution = json.load(open(attr_path))
        except Exception as e:
            log(f"attribution unreadable: {e!r}")

    def split_of(phase):
        if not attribution:
            return None
        return attribution.get("phases", {}).get(phase)

    # candidate levers ranked by attributed cost (python-phase walls + V-trace
    # splits when present). L-icattn stays stretch-gated (attempt only if 1-4
    # stall), per the plan lever menu.
    attn_split = split_of("attn_eager") or {}
    levers = [
        {"lever": "L-roll", "kind": "source",
         "targets": ["vendored_vllm/m9_captured_paged.py"],
         "mechanism": "rolling contiguous KV scratch; append-once row-write, "
                      "re-gather only on block-table discontinuity",
         "evidence_ms_per_tok": round(attn_ms, 3),
         "attribution": attn_split or "provisional: python phase wall only",
         "status": "candidate"},
        {"lever": "L-sync", "kind": "source",
         "targets": ["vendored_vllm/m9_captured_paged.py"],
         "mechanism": "single end-of-step ic sync + targeted pre-read syncs "
                      "(F-M8-P1-8 stitch carries torch+ic syncs)",
         "evidence_ms_per_tok": round(
             (attribution or {}).get("totals", {}).get("sync_wait_us", 0)
             / 1e3 / max(total_steps, 1), 3) if attribution else None,
         "attribution": (attribution or {}).get("totals"),
         "status": "candidate" if attribution else "needs-attribution"},
        {"lever": "L-stitch", "kind": "source",
         "targets": ["vendored_vllm/m9_captured_paged.py"],
         "mechanism": "collapse torch<->ic handoffs; pre-allocate pinned "
                      "staging per segment boundary (L4a pattern)",
         "evidence_ms_per_tok": round(residual_ms, 3),
         "attribution": split_of("residual") or "provisional: residual wall",
         "status": "candidate"},
        {"lever": "L-appbatch", "kind": "source",
         "targets": ["vendored_vllm/m9_captured_paged.py"],
         "mechanism": "append write shape: one staged buffer + single "
                      "strided copy per layer (36 tiny copies today)",
         "evidence_ms_per_tok": diag_append_ms,
         "attribution": "isolated microbench (append-only)",
         "status": "candidate"},
        {"lever": "L-icattn", "kind": "source",
         "targets": ["vendored_vllm/m9_captured_paged.py"],
         "mechanism": "attention staging via ic-owned buffers into capture "
                      "(exact-shape only; F-M9-5 forbids padded-N)",
         "evidence_ms_per_tok": None,
         "attribution": None,
         "status": "stretch-gated"},
    ]
    for lv in levers:
        if lv["lever"] in KNOWN_FAILED:
            lv["status"] = "known-failed"
            lv["reason"] = KNOWN_FAILED[lv["lever"]]
    ranked = [lv for lv in levers if lv["status"] == "candidate"
              and lv["evidence_ms_per_tok"]]
    ranked.sort(key=lambda lv: -(lv["evidence_ms_per_tok"] or 0))
    top = ranked[0] if ranked else None

    request_doc = {
        "schema": "autohelix-request (m9cp local variant)",
        "campaign_id": "cp-profile-8b",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "trace_mode": trace_mode,
        "metric": {"name": "cp_decode_ms_tok", "p50": p50,
                   "per_request": per_req_ms_tok,
                   "accounting": "decode wall / dec.step calls, "
                                 "10 req x 128 steps, ~63-tok prompts"},
        "phases": phases,
        "attribution_source": attribution.get("provenance") if attribution
        else "none — run the V-trace vertex (plan section 1.5)",
        "top_path": top["lever"] if top else None,
        "top_path_status": "ranked" if top else "insufficient_evidence",
        "levers": levers,
        "known_failed": KNOWN_FAILED,
    }
    os.makedirs(PROFILE_DIR, exist_ok=True)
    with open(os.path.join(PROFILE_DIR, "autohelix_request.json"), "w") as f:
        json.dump(request_doc, f, indent=1)
    # per-run evidence artifact
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "m9cp_observe_last.json"), "w") as f:
        json.dump(request_doc, f, indent=1)
    log(f"profile/autohelix_request.json written; top_path="
        f"{request_doc['top_path']}")

    print("READY", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
