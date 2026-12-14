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
  EAGER    KV arena append + exact-S attention (same math as TP4-eager =>
           bitwise-identical attention) -> fixed attn_partial
  AllReduce(attn_partial)  eager, in-place
  eager    h += attn_partial
  gB_{li}  ln2 -> gate/up -> silu*up -> down -> fixed down_partial
  AllReduce(down_partial)  eager, in-place
  eager    h += down_partial
  gC       lnf -> lm_head partial -> fixed logits_partial
  AllGather(logits_partial)  eager

Fallback granularity (capture-corruption ladder): M9CAP4_GRAN in
{full (default), mlp (gB+gC only), tail (gC only)}.

Fused-AllReduce variant: NOT attempted — o_partial is needed (reduced) as
input to ln2/gate before down_partial exists, so the two reductions per
layer cannot be merged into one collective without breaking the dependency
chain (documented, per plan).
"""
import os

import torch
import torch.nn.functional as F

from m9_tp4_model import TP4Rank, _rms, _rotate_half
import m9ccl

MAXLEN = 512
DT_BF16 = m9ccl.DT["bfloat16"]
OP_SUM = m9ccl.OP["sum"]


class CapturedTP4(TP4Rank):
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

        self._ic_sync = lambda: None  # set by ic-transport workers
        self.gA = [None] * self.L
        self.gB = [None] * self.L
        self.gC = None
        pool = torch.cuda.graph_pool_handle()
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
    # the TP4-eager T=1 path => bitwise-identical attention) ----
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
        self.cos_step.copy_(self.cos[s])
        self.sin_step.copy_(self.sin[s])
        self.h.copy_(self._w["embed_tokens.weight"][token_id].view(1, 1, -1))
        for li in range(self.L):
            if self.gA[li] is not None:
                self.gA[li].replay()
                self._ic_sync()
            else:
                self._fn_a(li)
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
