# SPDX-License-Identifier: Apache-2.0
"""M9-TP4 Stage 3: CAPTURED TP4 decoder (per-rank torch.cuda.CUDAGraph
segments) + eager ctypes infiniccl collectives in the stitch.

Port of the m9_captured_paged.py segment structure to per-rank TP, torch-only
(this TP4 model has NO ic GEMMs, so segments are CUDA graphs, not ic
InfiniRT segments; the F-M8-P1-8 ic-sync rule is therefore N/A on this path —
there are no ic streams. The torch.cuda.synchronize(dev) before every
collective is still required: HCCL NULL-stream kernels are host-synchronous
but do NOT order against pending default-stream torch work).

Segments per rank (fixed-address buffers only; collectives are
capture-unsafe -> always eager between replays):
  gA_{li}  ln1 -> q/k/v GEMM -> per-head QK norm -> rope (fixed cos/sin
           step bufs) -> fixed q_rope / k_rope / v
  gAT_{li,s} (cp-tp4 iter-2, L-capattn) KV arena append at row s + exact-S
           attention (same math as TP4-eager => bitwise-identical) + o_proj
           -> fixed attn_partial. One graph per (layer, s) pair; the graph
           body IS _attn_eager, so kernels and buffer addresses are identical
           to the eager path (bitwise by construction; per-graph random-input
           validation keeps the capture-corruption ladder).
  AllReduce(attn_partial)  eager, in-place
  eager    h += attn_partial
  gB_{li}  ln2 -> gate/up -> silu*up -> down -> fixed down_partial
  AllReduce(down_partial)  eager, in-place
  eager    h += down_partial
  gC       lnf -> lm_head partial -> fixed logits_partial
  AllGather(logits_partial)  eager

Fallback granularity (capture-corruption ladder): M9CAP4_GRAN in
{full (default), mlp (gB+gC only), tail (gC only)}; per-graph attention
validation failure falls back to the eager _attn_eager body for that
(layer, s) only.

L-capattn build discipline (cp-tp4 iter-2): the s-spanned graph set is built
lazily at the TOP of decode_step (before gA replays), where q_r/k_r/v_r and
the arena rows it touches are dead — they are re-produced by this step's gA
replays / attention appends before any read. Validation deliberately
randomizes the attention inputs and re-appends arena row s; everything it
touches is saved and restored, so live decode state is never observed
corrupted. Builds serialize across the four rank threads through a class
lock (F-M9-13: capture state is process-wide; concurrent capture in one
process would swallow other threads' launches).

cp-tp4 iter-3 (L-spanpool): per-span fresh mempools + sampled validation.
The iter-2 economics break at high s: the SHARED graph pool's block count
grows with every live graph and each new capture's allocations scan it
(superlinear span cost — span s 0..70 built in ~25 s, span s 137..202
incomplete after 20+ min; gen256 timed out at 1500 s AND 3000 s with
validation 100% clean: purely a cost wall). Each span now captures into its
own fresh mempool (per-span allocator cost stays flat; span scratch is a few
MB so VRAM stays bounded), and random-input validation runs on every
M9CAP4_VAL_EVERY-th graph (default 16) plus the span's first and last graph
— unchecked graphs are trusted, and the canonical observe gate (bitwise
captured-vs-eager over the full token sequence, votes matched across ranks)
remains the end-to-end acceptance check. Replay semantics and per-(layer, s)
graph granularity are UNCHANGED. Rejected alternative, documented: fixed-
shape bucketed graphs with masked softmax — padded-shape reductions use
different kernel/reduction order than the exact-(s+1) eager shapes, breaking
the bitwise gate by construction.

Fused-AllReduce variant: NOT attempted — o_partial is needed (reduced) as
input to ln2/gate before down_partial exists, so the two reductions per
layer cannot be merged into one collective without breaking the dependency
chain (documented, per plan).
"""
import os
import threading

import torch
import torch.nn.functional as F

from m9_tp4_model import TP4Rank, _rms, _rotate_half
import m9ccl

MAXLEN = 512
DT_BF16 = m9ccl.DT["bfloat16"]
OP_SUM = m9ccl.OP["sum"]
_GAT_SPAN = 65  # decode steps covered by one L-capattn build (observe: 32
                # tokens, C2 parity: 64 -> one build covers both)


class CapturedTP4(TP4Rank):
    # F-M9-13: torch capture state is process-wide; serialize every capture
    # (gA/gB/gC in build_graphs and the L-capattn sweep) across rank threads.
    _CAP_LOCK = threading.Lock()
    # cp-tp4 iter-4 (L-lockstepspan): all ranks wait at each span boundary so
    # no rank decodes (parks inside a pending hccl collective) while another
    # rank captures. Created once, parties = nranks.
    _SPAN_BARRIER = None

    def build_graphs(self, max_len=MAXLEN):
        self.max_len = max_len
        dev = self.torch_dev
        torch.cuda.set_device(dev)  # capture uses the CURRENT device
        self.gran = os.environ.get(
            "M9_GRAN", os.environ.get("M9CAP4_GRAN", "full"))
        self.h = torch.zeros(1, 1, self.hid, dtype=torch.bfloat16,
                             device=dev)
        self.cos_step = torch.zeros(1, 1, 1, self.HD, dtype=torch.bfloat16,
                                    device=dev)
        self.sin_step = torch.zeros(1, 1, 1, self.HD, dtype=torch.bfloat16,
                                    device=dev)
        self.q_r = torch.zeros(1, 1, self.qh, self.HD, dtype=torch.bfloat16,
                               device=dev)
        self.k_r = torch.zeros(1, 1, self.kvh, self.HD, dtype=torch.bfloat16,
                               device=dev)
        self.v_r = torch.zeros(1, 1, self.kvh, self.HD, dtype=torch.bfloat16,
                               device=dev)
        self.attn_p = torch.zeros(1, 1, self.hid, dtype=torch.bfloat16,
                                  device=dev)
        self.down_p = torch.zeros(1, 1, self.hid, dtype=torch.bfloat16,
                                  device=dev)
        self.logits_p = torch.zeros(1, self.vd, dtype=torch.bfloat16,
                                    device=dev)
        self.kv = {li: [torch.zeros(max_len, self.kvh, self.HD,
                                    dtype=torch.bfloat16, device=dev)
                        for _ in range(2)] for li in range(self.L)}
        # cp-tp4 iter-2 (L-capattn): per-(layer, s) attention graphs
        self.gat = {}
        self._gat_hi = -1

        self._ic_sync = lambda: None  # set by ic-transport workers
        self.gA = [None] * self.L
        self.gB = [None] * self.L
        self.gC = None
        pool = torch.cuda.graph_pool_handle()
        self._pool = pool  # gA/gB/gC segments keep the shared base pool; the
        # L-capattn sweep uses fresh PER-SPAN pools (iter-3, L-spanpool — see
        # _build_attn_graphs)
        # cp-tp4 iter-1 (L-capstream): torch.cuda.graph without an explicit
        # stream falls back to ONE class-level default capture stream, created
        # for whichever device was current at its first use in the process
        # (rank 0's card). Every other rank then "captures" on a
        # foreign-device stream: its closures run UNcaptured on the device
        # default stream and the graph instantiates EMPTY (F-M9-14) ->
        # random-input validation -> whole-rank eager fallback (73 eager
        # closures/step under the GIL). Capture on a stream of THIS rank's
        # device; replay semantics are unchanged (replay uses the current
        # stream of the replay-time device).
        self.cap_stream = torch.cuda.Stream(device=dev)
        # iter-4: shared span barrier, created once under the capture lock
        with CapturedTP4._CAP_LOCK:
            if CapturedTP4._SPAN_BARRIER is None:
                CapturedTP4._SPAN_BARRIER = threading.Barrier(self.nr)

        # P3/L4b TorchSegment pattern (infinitorch/services/graph/coordinator.py):
        # warmup on the CURRENT stream, synchronize, capture via
        # torch.cuda.graph with a shared pool. No hand-rolled side streams
        # (F-M9-13: capture state is process-wide; serialize across ranks).
        def capture(g, fn):
            fn()
            torch.cuda.synchronize(dev)
            with torch.cuda.graph(g, pool=pool, stream=self.cap_stream):
                fn()

        want_a = self.gran == "full"
        want_b = self.gran in ("full", "mlp")
        for li in range(self.L):
            if want_a:
                self.gA[li] = torch.cuda.CUDAGraph()
                capture(self.gA[li], (lambda i: lambda: self._fn_a(i))(li))
            if want_b:
                self.gB[li] = torch.cuda.CUDAGraph()
                capture(self.gB[li], (lambda i: lambda: self._fn_b(i))(li))
        self.gC = torch.cuda.CUDAGraph()
        capture(self.gC, self._fn_c)
        torch.cuda.synchronize(dev)
        self._validate_graphs()

    def _validate_graphs(self):
        """One-time check: eager fn vs graph replay must produce identical
        fixed-buffer contents, with RANDOM inputs (zeros make the GEMM
        comparison vacuous — any kernel returns 0). An empty/mis-captured
        graph (this build can capture empty silently — F-M9-14) or a
        kernel-selection mismatch inside capture is disabled and its eager
        closure is used instead."""
        dev = self.torch_dev
        bad = {"gA": 0, "gB": 0, "gC": 0}

        def chk(fn, graph, outs, ins):
            torch.cuda.set_device(dev)
            for t in ins:
                t.random_()  # randomize graph inputs
            fn()
            torch.cuda.synchronize(dev)
            want = [o.clone() for o in outs]
            for o in outs:
                o.zero_()
            graph.replay()
            torch.cuda.synchronize(dev)
            ok = all(torch.equal(o, w) for o, w in zip(outs, want))
            return ok

        h = self.h
        for li in range(self.L):
            if self.gA[li] is not None:
                if not chk(lambda: self._fn_a(li), self.gA[li],
                           [self.q_r, self.k_r, self.v_r], [h]):
                    self.gA[li] = None
                    bad["gA"] += 1
            if self.gB[li] is not None:
                if not chk(lambda: self._fn_b(li), self.gB[li],
                           [self.down_p], [h]):
                    self.gB[li] = None
                    bad["gB"] += 1
        if not chk(self._fn_c, self.gC, [self.logits_p], [h]):
            self.gC = None
            bad["gC"] += 1
        print("[m9cap4 r%d] graph validation (random-input): "
              "gA bad=%d gB bad=%d gC bad=%d (bad -> eager fallback)"
              % (self.rank, bad["gA"], bad["gB"], bad["gC"]), flush=True)

    # ---- cp-tp4 iter-2 (L-capattn) / iter-3 (L-spanpool): capture the eager
    # attention segment. iter-3: fresh mempool per span + sampled validation
    # (see the module docstring for the cost-wall evidence and the rejected
    # fixed-shape-bucket alternative). Graph granularity, replay semantics,
    # and the validation ladder semantics are UNCHANGED from iter-2. ----
    def _build_attn_graphs(self, hi):
        """Capture _attn_eager as one CUDA graph per (layer, s) for
        s in (self._gat_hi, hi]. Called at the TOP of decode_step, where the
        state validation touches is dead (q_r/k_r/v_r are stale pre-gA values,
        arena row s is re-appended before any read, attn_p is rewritten by
        this step's attention before its AllReduce). Serialized across rank
        threads via _CAP_LOCK (F-M9-13). Validation runs on every
        M9CAP4_VAL_EVERY-th graph (default 16) plus the span's first and last
        graph; a validation failure leaves that (layer, s) eager
        (capture-corruption ladder)."""
        if hi <= self._gat_hi:
            return
        lo = self._gat_hi + 1
        dev = self.torch_dev
        made = bad = 0
        val_every = int(os.environ.get("M9CAP4_VAL_EVERY", "16"))
        span_pool = torch.cuda.graph_pool_handle()  # iter-3: fresh per span
        idx = 0
        # iter-4 (L-lockstepspan): decode is lockstep through per-step
        # collectives, so all ranks reach this boundary in the same decode
        # step. Barrier in, serialized build, barrier out — no rank's decode
        # (parked hccl collective) ever overlaps another rank's capture.
        # iter-3 evidence: span s 137..202 completed on ranks 0/2 while
        # ranks 1/3 — building concurrently with the parked collectives —
        # stalled >35 min (cell died at its 3000 s timeout).
        self._span_barrier().wait()
        print("[m9cap4 r%d] L-lockstepspan: building span s %d..%d"
              % (self.rank, lo, hi), flush=True)
        with CapturedTP4._CAP_LOCK:
            if hi <= self._gat_hi:  # another rank built the span meanwhile
                return
            q_c = self.q_r.clone()
            k_c = self.k_r.clone()
            v_c = self.v_r.clone()
            p_c = self.attn_p.clone()
            for si in range(lo, hi + 1):
                for li in range(self.L):
                    ka, va = self.kv[li]
                    rk = ka[si].clone()
                    rv = va[si].clone()
                    g = torch.cuda.CUDAGraph()
                    fn = (lambda i, st: lambda: self._attn_eager(i, st))(
                        li, si)
                    fn()  # warmup on the current stream
                    torch.cuda.synchronize(dev)
                    with torch.cuda.graph(g, pool=span_pool,
                                          stream=self.cap_stream):
                        fn()
                    do_val = (idx % val_every == 0
                              or (si == hi and li == self.L - 1))
                    ok = self._chk_attn(fn, g) if do_val else True
                    # restore everything validation touched: arena row si,
                    # attn_p (q_r/k_r/v_r restored once after the sweep)
                    ka[si].copy_(rk)
                    va[si].copy_(rv)
                    self.attn_p.copy_(p_c)
                    if ok:
                        self.gat[(li, si)] = g
                        made += 1
                    else:
                        bad += 1
                    del rk, rv
                    idx += 1
            self.q_r.copy_(q_c)
            self.k_r.copy_(k_c)
            self.v_r.copy_(v_c)
            self._gat_hi = hi
            print("[m9cap4 r%d] L-lockstepspan: %d attention graphs live, "
                  "%d -> eager fallback (s %d..%d, pool=fresh/span, "
                  "val_every=%d)" % (self.rank, made, bad, lo, hi,
                                     val_every), flush=True)
        self._span_barrier().wait()

    def _span_barrier(self):
        return CapturedTP4._SPAN_BARRIER

    def _chk_attn(self, fn, graph):
        """Random-input validation for one attention graph (same contract as
        _validate_graphs: eager fn vs graph replay must leave attn_p
        bitwise-identical). Randomizes the attention inputs; the caller
        restores the touched live state."""
        dev = self.torch_dev
        torch.cuda.set_device(dev)
        for t in (self.q_r, self.k_r, self.v_r):
            t.random_()
        fn()
        torch.cuda.synchronize(dev)
        want = self.attn_p.clone()
        self.attn_p.zero_()
        graph.replay()
        torch.cuda.synchronize(dev)
        return bool(torch.equal(self.attn_p, want))

    # ---- segment closures (fixed-address in/out only) ----
    def _fn_a(self, li):
        W = self._w
        p = f"layers.{li}."
        x = _rms(self.h, W[p + "input_layernorm.weight"], self.eps).to(
            torch.bfloat16)
        q = (x @ W[p + "self_attn.q_proj.weight"].T).view(
            1, 1, self.qh, self.HD)
        k = (x @ W[p + "self_attn.k_proj.weight"].T).view(
            1, 1, self.kvh, self.HD)
        v = (x @ W[p + "self_attn.v_proj.weight"].T).view(
            1, 1, self.kvh, self.HD)
        q = _rms(q, W[p + "self_attn.q_norm.weight"], self.eps).to(
            torch.bfloat16)
        k = _rms(k, W[p + "self_attn.k_norm.weight"], self.eps).to(
            torch.bfloat16)
        q = (q * self.cos_step + _rotate_half(q) * self.sin_step).to(
            torch.bfloat16)
        k = (k * self.cos_step + _rotate_half(k) * self.sin_step).to(
            torch.bfloat16)
        self.q_r.copy_(q)
        self.k_r.copy_(k)
        self.v_r.copy_(v)

    def _fn_b(self, li):
        W = self._w
        p = f"layers.{li}."
        x2 = _rms(self.h, W[p + "post_attention_layernorm.weight"],
                  self.eps).to(torch.bfloat16)
        g = x2 @ W[p + "mlp.gate_proj.weight"].T
        u = x2 @ W[p + "mlp.up_proj.weight"].T
        act = F.silu(g.float()).to(torch.bfloat16) * u
        self.down_p.copy_(act @ W[p + "mlp.down_proj.weight"].T)

    def _fn_c(self):
        hn = _rms(self.h, self._w["norm.weight"], self.eps).to(
            torch.bfloat16)
        self.logits_p.copy_(hn.view(1, self.hid) @ self._w[
            "lm_head.weight"].T)

    # ---- eager attention over the KV arena (exact-S; same op sequence as
    # the TP4-eager T=1 path => bitwise-identical attention). This body is
    # also the L-capattn graph body (captured verbatim per (layer, s)) and
    # the per-graph fallback. ----
    def _attn_eager(self, li, s):
        W = self._w
        p = f"layers.{li}.self_attn."
        ka, va = self.kv[li]
        ka[s] = self.k_r[0, 0]
        va[s] = self.v_r[0, 0]
        K = ka[:s + 1].transpose(0, 1)[None]        # (1,kvh,S,HD)
        V = va[:s + 1].transpose(0, 1)[None]
        K = K.repeat_interleave(self.qh // self.kvh, dim=1)
        V = V.repeat_interleave(self.qh // self.kvh, dim=1)
        q = self.q_r.transpose(1, 2)                # (1,qh,1,HD)
        sc = (q * (self.HD ** -0.5)).to(torch.bfloat16) @ K.transpose(-1, -2)
        probs = torch.softmax(sc.float(), -1).to(torch.bfloat16)
        o = (probs @ V).transpose(1, 2).reshape(1, 1, self.qd)
        self.attn_p.copy_(o @ W[p + "o_proj.weight"].T)

    # ---- collectives with explicit device sync ----
    def _ar(self, t):
        torch.cuda.synchronize(self.dev)
        rc = self.ccl.allreduce(t.data_ptr(), t.data_ptr(), t.numel(),
                                DT_BF16, OP_SUM, self.comm, None)
        if rc:
            raise RuntimeError("AllReduce: " + m9ccl.str_result(rc))
        return t

    def _ag(self, t):
        torch.cuda.synchronize(self.dev)
        out = torch.empty(self.nr * t.numel(), dtype=t.dtype, device=t.device)
        rc = self.ccl.allgather(t.data_ptr(), out.data_ptr(), t.numel(),
                                DT_BF16, self.comm, None)
        if rc:
            raise RuntimeError("AllGather: " + m9ccl.str_result(rc))
        return out

    def seed_cache(self, caches):
        """Copy the eager-prefill KV caches into the per-layer arenas."""
        n = caches["len"]
        for li in range(self.L):
            self.kv[li][0][:n] = torch.cat(caches[li][0], dim=1)[0]
            self.kv[li][1][:n] = torch.cat(caches[li][1], dim=1)[0]
        return n

    def decode_step(self, token_id, s):
        """One captured decode step; s = KV length BEFORE this token.
        Returns full logits (1, V)."""
        torch.cuda.set_device(self.torch_dev)
        # cp-tp4 iter-2 (L-capattn) / iter-3 (L-spanpool): build/extend the
        # per-(layer, s) attention graphs BEFORE any gA replay of this step,
        # where the state the build's validation touches is dead.
        if s > self._gat_hi:
            self._build_attn_graphs(min(s + _GAT_SPAN, self.max_len - 1))
        self.cos_step.copy_(self.cos[s])
        self.sin_step.copy_(self.sin[s])
        self.h.copy_(self._w["embed_tokens.weight"][token_id].view(1, 1, -1))
        for li in range(self.L):
            if self.gA[li] is not None:
                self.gA[li].replay()
                self._ic_sync()
            else:
                self._fn_a(li)
            g = self.gat.get((li, s))
            if g is not None:
                g.replay()
                self._ic_sync()
            else:
                self._attn_eager(li, s)
            self._ar(self.attn_p)
            self.h += self.attn_p
            if self.gB[li] is not None:
                self.gB[li].replay()
                self._ic_sync()
            else:
                self._fn_b(li)
            self._ar(self.down_p)
            self.h += self.down_p
        if self.gC is not None:
            self.gC.replay()
            self._ic_sync()
        else:
            self._fn_c()
        gathered = self._ag(self.logits_p)
        return gathered.view(1, self.nr * self.vd)

    def prefill(self, token_ids):
        """Eager prefill via the inherited TP4Rank forward."""
        caches = self.new_cache()
        logits = self.forward(token_ids, caches)
        return logits, caches
