# SPDX-License-Identifier: Apache-2.0
"""M9-TP4 Stage 3b: ic InfiniRT segmented-graph TP4 decoder.

torch.cuda.CUDAGraph capture is single-device per process on this build
(F-M9-14), but infinicore graph recording WORKS per device (probe:
start_graph_recording after _ctx.set_device(dev), bitwise replay verified on
cards 4-7). So the captured GEMM chains are ic segments; norms/rope/attention
stay eager torch (small ops), collectives stay eager (capture-unsafe).

Per rank per layer:
  eager ln1 -> fixed ic buf x1
  icA_li    q2/k2/v2 = x1 @ Wq/k/v.T   (InfiniRT graph, 3 matmul_)
  eager     qk norm + rope -> q_rope/k_rope; v2 used directly
  eager     attention (exact-S arena) -> attn_out; o matmul -> attn_p
  AllReduce(attn_p)  [eager]  -> h += attn_p
  eager ln2 -> fixed ic buf x2
  icB_li    gate/up = x2 @ Wg/Wu.T
  eager     silu(g)*u -> act buf
  icD_li    down_partial = act @ Wd.T
  AllReduce(down_partial) -> h += down_partial
tail:
  eager lnf -> fixed ic buf; icT: logits_partial; AllGather

Sync discipline (F-M8-P1-8, probe-proven): torch.cuda.synchronize(dev)
before every ic replay that READS torch-written buffers (ic stream must not
start early), and _ctx.sync_stream() after every ic replay / before torch
reads ic-written buffers. HCCL calls additionally preceded by a device sync.
"""
import torch
import torch.nn.functional as F

from m9_tp4_model import TP4Rank, _rms, _rotate_half
import infinitorch as it
from infinitorch import empty, from_torch
from infinicore.lib import _infinicore as _C
from infinicore import context as _ctx
import m9ccl

MAXLEN = 512
DT_BF16 = m9ccl.DT["bfloat16"]
OP_SUM = m9ccl.OP["sum"]


class IcGraph:
    def __init__(self, name, fn, dev, warmup=2):
        self.name, self._fn, self.dev = name, fn, dev
        torch.cuda.set_device(self.torch_dev)
        for _ in range(warmup):
            fn()
        _ctx.sync_stream()
        torch.cuda.synchronize(self.idx)
        _ctx.set_device(dev)
        _ctx.start_graph_recording()
        fn()
        self.graph = _ctx.stop_graph_recording()
        _ctx.sync_stream()

    def replay(self):
        self.graph.run()


class ICTP4(TP4Rank):
    """TP4Rank shard with ic-segment GEMM chains."""

    def build_ic_segments(self, max_len=MAXLEN):
        self.max_len = max_len
        dev = self.ic_dev = self.dev_str = "mars:%d" % self.dev
        self.idx = self.dev
        _ctx.set_device(dev)
        W = self._w
        self.h = empty(1, 1, self.hid, dtype=it.dtype.bfloat16, device=dev)
        self.h_t = self.h.to_torch()
        self.x1 = empty(1, 1, self.hid, dtype=it.dtype.bfloat16, device=dev)
        self.x1_t = self.x1.to_torch()
        self.q2 = empty(1, 1, self.qd, dtype=it.dtype.bfloat16, device=dev)
        self.k2 = empty(1, 1, self.kvd, dtype=it.dtype.bfloat16, device=dev)
        self.v2 = empty(1, 1, self.kvd, dtype=it.dtype.bfloat16, device=dev)
        self.q2_t, self.k2_t, self.v2_t = (self.q2.to_torch(),
                                           self.k2.to_torch(),
                                           self.v2.to_torch())
        self.q_rope = empty(1, 1, self.qh, self.HD, dtype=it.dtype.bfloat16,
                            device=dev)
        self.k_rope = empty(1, 1, self.kvh, self.HD, dtype=it.dtype.bfloat16,
                            device=dev)
        self.q_rope_t, self.k_rope_t = (self.q_rope.to_torch(),
                                        self.k_rope.to_torch())
        self.attn_out = empty(1, 1, self.qd, dtype=it.dtype.bfloat16,
                              device=dev)
        self.attn_p = empty(1, 1, self.hid, dtype=it.dtype.bfloat16,
                            device=dev)
        self.attn_p_t = self.attn_p.to_torch()
        self.x2 = empty(1, 1, self.hid, dtype=it.dtype.bfloat16, device=dev)
        self.x2_t = self.x2.to_torch()
        self.gate = empty(1, 1, self.id, dtype=it.dtype.bfloat16, device=dev)
        self.up = empty(1, 1, self.id, dtype=it.dtype.bfloat16, device=dev)
        self.gate_t, self.up_t = self.gate.to_torch(), self.up.to_torch()
        self.act = empty(1, 1, self.id, dtype=it.dtype.bfloat16, device=dev)
        self.act_t = self.act.to_torch()
        self.down_p = empty(1, 1, self.hid, dtype=it.dtype.bfloat16,
                            device=dev)
        self.down_p_t = self.down_p.to_torch()
        self.xf = empty(1, 1, self.hid, dtype=it.dtype.bfloat16, device=dev)
        self.xf_t = self.xf.to_torch()
        self.logits_p = empty(1, self.vd, dtype=it.dtype.bfloat16, device=dev)
        self.logits_p_t = self.logits_p.to_torch()
        self.cos_step = torch.zeros(1, 1, 1, self.HD, dtype=torch.bfloat16,
                                    device=self.torch_dev)
        self.sin_step = torch.zeros(1, 1, 1, self.HD, dtype=torch.bfloat16,
                                    device=self.torch_dev)
        self.kv = {li: [torch.zeros(max_len, self.kvh, self.HD,
                                    dtype=torch.bfloat16,
                                    device=self.torch_dev)
                        for _ in range(2)] for li in range(self.L)}

        # foreign weight handles (fixed address, retained once)
        def FW(k):
            h = from_torch(W[k])
            _ctx.retain_external(h._prov.data, h._prov.nbytes)
            return h

        self.wq = [FW(f"layers.{li}.self_attn.q_proj.weight") for li in range(self.L)]
        self.wk = [FW(f"layers.{li}.self_attn.k_proj.weight") for li in range(self.L)]
        self.wv = [FW(f"layers.{li}.self_attn.v_proj.weight") for li in range(self.L)]
        self.wo = [FW(f"layers.{li}.self_attn.o_proj.weight") for li in range(self.L)]
        self.wg = [FW(f"layers.{li}.mlp.gate_proj.weight") for li in range(self.L)]
        self.wu = [FW(f"layers.{li}.mlp.up_proj.weight") for li in range(self.L)]
        self.wd = [FW(f"layers.{li}.mlp.down_proj.weight") for li in range(self.L)]
        self.wlm = FW("lm_head.weight")

        self.gA = []
        self.gO = []
        self.gB = []
        self.gD = []
        for li in range(self.L):
            wq, wk, wv = self.wq[li], self.wk[li], self.wv[li]

            def fn_a(li=li, wq=wq, wk=wk, wv=wv):
                _C.matmul_(self.q2._u, self.x1._u, wq._u, 1.0)
                _C.matmul_(self.k2._u, self.x1._u, wk._u, 1.0)
                _C.matmul_(self.v2._u, self.x1._u, wv._u, 1.0)

            self.gA.append(self._record(f"gA{li}", fn_a))

            def fn_o(li=li, wo=self.wo[li]):
                _C.matmul_(self.attn_p._u, self.attn_out._u, wo._u, 1.0)

            self.gO.append(self._record(f"gO{li}", fn_o))

            def fn_b(li=li, wg=self.wg[li], wu=self.wu[li]):
                _C.matmul_(self.gate._u, self.x2._u, wg._u, 1.0)
                _C.matmul_(self.up._u, self.x2._u, wu._u, 1.0)

            self.gB.append(self._record(f"gB{li}", fn_b))

            def fn_d(li=li, wd=self.wd[li]):
                _C.matmul_(self.down_p._u, self.act._u, wd._u, 1.0)

            self.gD.append(self._record(f"gD{li}", fn_d))

        def fn_t(wlm=self.wlm):
            _C.matmul_(self.logits_p._u, self.xf._u, wlm._u, 1.0)

        self.gT = self._record("gT", fn_t)
        _ctx.set_device(dev)
        torch.cuda.synchronize(self.dev)

    def _record(self, name, fn):
        _ctx.set_device(self.dev_str)
        for _ in range(2):
            fn()
        _ctx.sync_stream()
        torch.cuda.synchronize(self.dev)
        _ctx.start_graph_recording()
        fn()
        g = _ctx.stop_graph_recording()
        _ctx.sync_stream()
        return g

    # ---- stitch helpers ----
    def _pre_ic(self):
        """torch work done; let ic stream start."""
        torch.cuda.synchronize(self.dev)

    def _post_ic(self):
        """ic work done; let torch read."""
        _ctx.set_device(self.dev_str)
        _ctx.sync_stream()

    def _ar(self, t):
        torch.cuda.synchronize(self.dev)
        rc = self.ccl.allreduce(t.data_ptr(), t.data_ptr(), t.numel(),
                                DT_BF16, OP_SUM, self.comm, None)
        if rc:
            raise RuntimeError("AllReduce: " + m9ccl.str_result(rc))

    def _ag(self, t):
        torch.cuda.synchronize(self.dev)
        out = torch.empty(4 * t.numel(), dtype=torch.bfloat16,
                          device=self.torch_dev)
        rc = self.ccl.allgather(t.data_ptr(), out.data_ptr(), t.numel(),
                                DT_BF16, self.comm, None)
        if rc:
            raise RuntimeError("AllGather: " + m9ccl.str_result(rc))
        return out

    def seed_cache(self, caches):
        n = caches["len"]
        for li in range(self.L):
            self.kv[li][0][:n] = torch.cat(caches[li][0], dim=1)[0]
            self.kv[li][1][:n] = torch.cat(caches[li][1], dim=1)[0]
        return n

    def decode_step(self, token_id, s):
        torch.cuda.set_device(self.torch_dev)
        self.cos_step.copy_(self.cos[s])
        self.sin_step.copy_(self.sin[s])
        # eager embed into fixed ic buf h (h_t is a torch view of it)
        self.h_t.copy_(self._w["embed_tokens.weight"][token_id].view(1, 1, -1))
        scale = self.HD ** -0.5
        for li in range(self.L):
            p = f"layers.{li}."
            # ln1 (eager torch) -> x1 buf
            xf = self.h_t.float()
            self.x1_t.copy_((self._w[p + "input_layernorm.weight"].float() *
                             (xf * torch.rsqrt(xf.pow(2).mean(
                                 -1, keepdim=True) + self.eps))).to(
                                 torch.bfloat16))
            self._pre_ic()
            self.gA[li].replay()
            self._post_ic()
            # qk norm + rope (eager torch) -> q_rope/k_rope
            def rn(x4, w):
                f = x4.float()
                return (w * (f * torch.rsqrt(f.pow(2).mean(
                    -1, keepdim=True) + 1e-06))).to(torch.bfloat16)
            q4 = self.q2_t.view(1, 1, self.qh, self.HD)
            k4 = self.k2_t.view(1, 1, self.kvh, self.HD)
            q = rn(q4, self._w[p + "self_attn.q_norm.weight"])
            k = rn(k4, self._w[p + "self_attn.k_norm.weight"])
            self.q_rope_t.copy_(q * self.cos_step +
                                _rotate_half(q) * self.sin_step)
            self.k_rope_t.copy_(k * self.cos_step +
                                _rotate_half(k) * self.sin_step)
            # eager attention (exact-S arena)
            ka, va = self.kv[li]
            ka[s] = self.k_rope_t[0, 0]
            va[s] = self.v2_t[0, 0]
            K = ka[:s + 1].transpose(0, 1)[None].repeat_interleave(
                self.qh // self.kvh, dim=1)
            V = va[:s + 1].transpose(0, 1)[None].repeat_interleave(
                self.qh // self.kvh, dim=1)
            qh = self.q_rope_t.transpose(1, 2)          # (1,qh,1,HD)
            sc = (qh * scale).to(torch.bfloat16) @ K.transpose(-1, -2)
            probs = torch.softmax(sc.float(), -1).to(torch.bfloat16)
            o = (probs @ V).transpose(1, 2).reshape(1, 1, self.qd)
            self.attn_out.to_torch().copy_(o)
            self._pre_ic()
            self.gO[li].replay()
            self._post_ic()
            self._ar(self.attn_p)
            self.h_t += self.attn_p_t
            # ln2
            xf = self.h_t.float()
            self.x2_t.copy_((self._w[p + "post_attention_layernorm.weight"]
                             .float() * (xf * torch.rsqrt(
                                 xf.pow(2).mean(-1, keepdim=True) +
                                 self.eps))).to(torch.bfloat16))
            self._pre_ic()
            self.gB[li].replay()
            self._post_ic()
            act = F.silu(self.gate_t.float()).to(torch.bfloat16) * self.up_t
            self.act_t.copy_(act)
            self._pre_ic()
            self.gD[li].replay()
            self._post_ic()
            self._ar(self.down_p)
            self.h_t += self.down_p_t
        # lnf
        xf = self.h_t.float()
        self.xf_t.copy_((self._w["norm.weight"].float() * (xf * torch.rsqrt(
            xf.pow(2).mean(-1, keepdim=True) + self.eps))).to(
            torch.bfloat16))
        self._pre_ic()
        self.gT.replay()
        self._post_ic()
        gathered = self._ag(self.logits_p)
        return gathered.view(1, 4 * self.vd)
