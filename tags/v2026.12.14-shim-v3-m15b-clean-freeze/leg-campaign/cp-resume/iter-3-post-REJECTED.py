# SPDX-License-Identifier: Apache-2.0
"""M9-P3: CAPTURED paged decoder for the M8 vendored model.

Ports the L4b-proven CapturedStaticDecoder shape
(infinitorch/hf/models/qwen3.py) to the M8 paged service:

  per layer (stream order, L3 contract — never reordered):
    ln1_{li}    torch seg  input_layernorm (fp32 RMSNorm math == compat
                           RMSNorm) -> fixed ln1 buffer
    proj_{li}   ic seg     q/k/v ic GEMMs (C.matmul_, (in,out) wT weights)
                           -> fixed q2/k2/v2 buffers
    pre_attn_{li} torch seg per-head q/k RMSNorm + L4a fused rotate
                           (fixed-address sin_neg) -> q_rope/k_rope
    EAGER       KV append into the paged pool slots + attention
                           (_scores_out over the host-table gather). Kept
                           eager per the F-M9/L4b rule: in-graph dynamic
                           indexing corrupts on this vendor build, and the
                           block table is host-side state.
    o_{li}      ic seg     o_proj GEMM + residual add into h
    ln2_{li}    torch seg  post_attention_layernorm -> fixed ln2 buffer
    mlpa_{li}   ic seg     gate/up GEMMs
    act_{li}    torch seg  silu(gate)*up (torch kernel == eager Qwen2MLP)
    mlpb_{li}   ic seg     down GEMM + residual add into h
  tail:
    lnf         torch seg  final RMSNorm
    lmh         torch seg  logits = lnf @ lm_head.T (torch GEMM, bitwise ==
                           eager LogitsProcessor; captured for launch count)

  step() = eager embed + eager cos/sin/sin_neg staging + replays + ONE
  _ictx.sync_stream() + one torch.cuda.synchronize() at the step boundary
  (F-M8-P1-8: qwen3.py precedent — sync once per decode step).

Segment granularity is tunable via M9CAP_PARTIAL=1: only the post-attention
chain (o_/ln2_/mlpa_/act_/mlpb_/lnf_/lmh_) is captured; ln1_/proj_/pre_attn_
run their SAME closures eagerly (bitwise identical either way — fallback
rule from the P3 budget discipline: fewer segments, no corruption).
"""
import os as _os

import torch as _torch  # real vendor torch (bridge tier)
import torch.nn.functional as _F

import infinitorch as it
from infinitorch import empty, from_torch


class CapturedPagedDecoder:
    """Captured T=1 paged decoder over an M8PagedKV service + vendored model."""

    def __init__(self, model, svc, device_index=0, partial=None):
        from infinitorch.services.graph import GraphCoordinator
        from infinitorch.services.foreign_stream import foreign_stream_attach
        from infinicore.lib import _infinicore as _C
        from infinicore import context as _ctx

        self._C, self._ctx = _C, _ctx
        self.model = model
        self.svc = svc
        self.cfg = c = model.config
        foreign_stream_attach()

        L, H, KV, HD = (c.num_hidden_layers, c.num_attention_heads,
                        c.num_key_value_heads, c.head_dim)
        self.L, self.H, self.KV, self.HD = L, H, KV, HD
        self.scale = HD ** -0.5
        self.layers = list(model.model.layers)
        self.dev = f"mars:{device_index}"
        self.torch_dev = _torch.device("cuda", device_index)
        self._w = {}
        self.partial = (bool(int(_os.environ.get("M9CAP_PARTIAL", "0")))
                        if partial is None else bool(partial))

        def W(t):
            """Wrap a torch tensor as a retained foreign ic handle (fixed
            address; retained ONCE before any recording — ic graphs reject
            unretained foreign operands)."""
            key = id(t)
            if key not in self._w:
                h = from_torch(t)
                _ctx.retain_external(h._prov.data, h._prov.nbytes)
                self._w[key] = h
            return self._w[key]

        self._get_w = W

        # ---- global fixed buffers ----
        self.h = empty(1, c.hidden_size, dtype=it.dtype.bfloat16, device=self.dev)
        self.h_t = self.h.to_torch()          # torch view (fixed address)
        self.tok_t = _torch.zeros(1, dtype=_torch.int64, device=self.torch_dev)
        self.logits_t = _torch.zeros(1, c.vocab_size, dtype=_torch.bfloat16,
                                     device=self.torch_dev)

        # ---- rope statics (L4b: fixed-address sin_neg) ----
        # inv_freq stolen from the model's own rotary module so the table is
        # computed with the IDENTICAL fp32 inv_freq the eager path uses.
        # L-stitch (cp-resume iter 3): the per-position rope staging is ONE
        # copy per step — [cos | sin_neg] packed as a single contiguous
        # row written into one fixed buffer; cos_step and the captured
        # graphs' sin_neg operand are views into that buffer (same fixed
        # addresses the pre_attn graphs bake at capture). The sin rows are
        # pre-negated at init with the SAME bf16 ±1.0 multiply the per-step
        # path applied — a sign flip is exact in bf16, so the staged bytes
        # are identical.
        inv = self.layers[0].self_attn.rotary_emb.inv_freq.to(self.torch_dev)
        pos = _torch.arange(4096 * 2, device=self.torch_dev).float()
        tab = _torch.cat((pos[:, None] * inv[None, :],
                          pos[:, None] * inv[None, :]), -1)
        self.cos_tab = tab.cos().to(_torch.bfloat16)
        self.sin_tab = tab.sin().to(_torch.bfloat16)
        self._HD2 = HD // 2
        negsign = _torch.cat(
            (_torch.full((1, 1, 1, self._HD2), -1.0, device=self.torch_dev,
                         dtype=_torch.bfloat16),
             _torch.ones((1, 1, 1, self._HD2), device=self.torch_dev,
                         dtype=_torch.bfloat16)), dim=-1)
        self._cs_tab = _torch.cat(
            (self.cos_tab, self.sin_tab * negsign.view(-1)),
            dim=-1).contiguous()
        self._cs_buf = _torch.zeros(1, 1, 1, 2 * HD, device=self.torch_dev,
                                    dtype=_torch.bfloat16)
        self.cos_step = self._cs_buf[..., :HD]
        self._sin_neg_buf = self._cs_buf[..., HD:]
        # device-resident block-table staging: the gather runs index_select
        # on a PREBUILT device index (one H2D per step) instead of converting
        # the host list per layer (a pageable H2D per layer can drain the
        # stream — measured 38 ms/step attention cost, prof4)
        self._tbl_t = _torch.zeros(64, dtype=_torch.int64,
                                   device=self.torch_dev)
        # L-roll (cp-profile-8b iter 1): rolling contiguous KV scratch.
        # Per request: a decoder-owned contiguous [cap, KV, HD] K/V pair
        # extended by ONE row copy per layer per step (2 KB) instead of
        # re-gathering the whole block table every step (index_select ==
        # a full block-gather copy, 2 ops + 1 H2D staging PER LAYER PER
        # STEP today). Rebuilt with the IDENTICAL index_select bytes on
        # any table change (admission of a new block, CoW, fork, first
        # step after prefill) — downstream ops see the same shape, same
        # strides, same bytes, so F-M9-5 GEMM N/stride sensitivity and the
        # gm81/82 bitwise gates are untouched. Scratch never aliases pool
        # memory (F-M8-P1-3 clone discipline).
        self._roll = {}       # req -> {"table", "t", "k", "v"}
        self._roll_req = None

        # ---- per-layer fixed buffers ----
        mk = lambda *s: empty(*s, dtype=it.dtype.bfloat16, device=self.dev)  # noqa: E731
        self.ln1 = [mk(1, c.hidden_size) for _ in range(L)]
        self.q2 = [mk(1, H * HD) for _ in range(L)]
        self.k2 = [mk(1, KV * HD) for _ in range(L)]
        self.v2 = [mk(1, KV * HD) for _ in range(L)]
        self.q_rope = [mk(1, H * HD) for _ in range(L)]
        self.k_rope = [mk(1, KV * HD) for _ in range(L)]
        self.attn_out = [mk(1, H * HD) for _ in range(L)]
        self.o_out = [mk(1, c.hidden_size) for _ in range(L)]
        self.ln2 = [mk(1, c.hidden_size) for _ in range(L)]
        self.gate = [mk(1, c.intermediate_size) for _ in range(L)]
        self.up = [mk(1, c.intermediate_size) for _ in range(L)]
        self.act = [mk(1, c.intermediate_size) for _ in range(L)]
        self.mlp_out = [mk(1, c.hidden_size) for _ in range(L)]
        # torch views (fixed addresses) of the ic buffers
        self.ln1_t = [b.to_torch() for b in self.ln1]
        self.q2_t = [b.to_torch() for b in self.q2]
        self.k2_t = [b.to_torch() for b in self.k2]
        self.v2_t = [b.to_torch() for b in self.v2]
        self.q_rope_t = [b.to_torch() for b in self.q_rope]
        self.k_rope_t = [b.to_torch() for b in self.k_rope]
        self.attn_out_t = [b.to_torch() for b in self.attn_out]
        self.ln2_t = [b.to_torch() for b in self.ln2]
        self.gate_t = [b.to_torch() for b in self.gate]
        self.up_t = [b.to_torch() for b in self.up]
        self.act_t = [b.to_torch() for b in self.act]
        self.lnf = mk(1, c.hidden_size)
        self.lnf_t = self.lnf.to_torch()

        # weights: (in, out) wT copies for the ic GEMMs (same materialization
        # the eager Linear ic path caches); static after load.
        self._wqkv = [[W(l.self_attn.q_proj.weight.t().contiguous()),
                       W(l.self_attn.k_proj.weight.t().contiguous()),
                       W(l.self_attn.v_proj.weight.t().contiguous())]
                      for l in self.layers]
        self._wo = [W(l.self_attn.o_proj.weight.t().contiguous())
                    for l in self.layers]
        self._wg = [W(l.mlp.gate_proj.weight.t().contiguous())
                    for l in self.layers]
        self._wu = [W(l.mlp.up_proj.weight.t().contiguous())
                    for l in self.layers]
        self._wd = [W(l.mlp.down_proj.weight.t().contiguous())
                    for l in self.layers]
        self._wln1 = [l.input_layernorm.weight for l in self.layers]
        self._wln2 = [l.post_attention_layernorm.weight for l in self.layers]
        self._wqn = [l.self_attn.q_norm.weight for l in self.layers]
        self._wkn = [l.self_attn.k_norm.weight for l in self.layers]
        self._wlnf = self.model.model.norm.weight
        self._wemb = self.model.model.embed_tokens.weight
        self._wlm = self.model.lm_head.weight  # (vocab, hidden); tied-safe

        # ---- coordinator segments ----
        self.coord = GraphCoordinator()
        self._fns = {}   # name -> eager closure (fallback for partial mode)
        self.graph_pool = _torch.cuda.graph_pool_handle()
        eps = c.rms_norm_eps
        C = self._C

        for li, layer in enumerate(self.layers):
            wq, wk, wv = self._wqkv[li]
            Hn, KVn, HDn = self.H, self.KV, self.HD

            def seg_ln1(li=li, w=self._wln1[li]):
                # compat RMSNorm single-arg math, fp32 chain, into fixed buf
                xf = self.h_t.float()
                out = w * (xf * _torch.rsqrt(
                    xf.pow(2).mean(-1, keepdim=True) + eps)).to(_torch.bfloat16)
                self.ln1_t[li].copy_(out)

            def seg_proj(li=li, wq=wq, wk=wk, wv=wv):
                C.matmul_(self.q2[li]._u, self.ln1[li]._u, wq._u, 1.0)
                C.matmul_(self.k2[li]._u, self.ln1[li]._u, wk._u, 1.0)
                C.matmul_(self.v2[li]._u, self.ln1[li]._u, wv._u, 1.0)

            def seg_pre_attn(li=li, wqn=self._wqn[li], wkn=self._wkn[li],
                             cos=self.cos_step, sin_neg=self._sin_neg_buf,
                             H=Hn, KV=KVn, HD=HDn):
                def rn(x4, w):
                    xf = x4.float()
                    return w * (xf * _torch.rsqrt(
                        xf.pow(2).mean(-1, keepdim=True) + 1e-06)).to(x4.dtype)

                def rot(x4):
                    x1, x2 = x4[..., :HD // 2], x4[..., HD // 2:]
                    return x4 * cos + _torch.cat((x2, x1), dim=-1) * sin_neg

                q4 = rn(self.q2_t[li].view(1, H, 1, HD), wqn)
                k4 = rn(self.k2_t[li].view(1, KV, 1, HD), wkn)
                self.q_rope_t[li].copy_(rot(q4).reshape(1, H * HD))
                self.k_rope_t[li].copy_(rot(k4).reshape(1, KV * HD))

            def seg_o(li=li, wo=self._wo[li]):
                C.matmul_(self.o_out[li]._u, self.attn_out[li]._u, wo._u, 1.0)
                C.add_(self.h._u, self.h._u, self.o_out[li]._u)  # residual, recorded

            def seg_ln2(li=li, w=self._wln2[li]):
                xf = self.h_t.float()
                out = w * (xf * _torch.rsqrt(
                    xf.pow(2).mean(-1, keepdim=True) + eps)).to(_torch.bfloat16)
                self.ln2_t[li].copy_(out)

            def seg_mlpa(li=li, wg=self._wg[li], wu=self._wu[li]):
                C.matmul_(self.gate[li]._u, self.ln2[li]._u, wg._u, 1.0)
                C.matmul_(self.up[li]._u, self.ln2[li]._u, wu._u, 1.0)

            def seg_act(li=li):
                # torch kernel == eager Qwen2MLP: F.silu(gate) * up
                h = _F.silu(self.gate_t[li]) * self.up_t[li]
                self.act_t[li].copy_(h)

            def seg_mlpb(li=li, wd=self._wd[li]):
                C.matmul_(self.mlp_out[li]._u, self.act[li]._u, wd._u, 1.0)
                C.add_(self.h._u, self.h._u, self.mlp_out[li]._u)  # residual

            for name, fn, kind in (("ln1", seg_ln1, "torch"),
                                   ("proj", seg_proj, "ic"),
                                   ("pre_attn", seg_pre_attn, "torch"),
                                   ("o", seg_o, "ic"),
                                   ("ln2", seg_ln2, "torch"),
                                   ("mlpa", seg_mlpa, "ic"),
                                   ("act", seg_act, "torch"),
                                   ("mlpb", seg_mlpb, "ic")):
                full = f"{name}_{li}"
                self._fns[full] = fn
                if kind == "ic":
                    self.coord.ic(full, fn)
                else:
                    self.coord.torch_seg(full, fn, pool=self.graph_pool)

        # ---- tail ----
        def seg_lnf():
            xf = self.h_t.float()
            out = self._wlnf * (xf * _torch.rsqrt(
                xf.pow(2).mean(-1, keepdim=True) + eps)).to(_torch.bfloat16)
            self.lnf_t.copy_(out)

        def seg_lmh():
            # torch GEMM == eager LogitsProcessor (h @ lm_head.weight.T)
            _torch.matmul(self.lnf_t, self._wlm.t(), out=self.logits_t)

        self._fns["lnf"] = seg_lnf
        self._fns["lmh"] = seg_lmh
        self.coord.torch_seg("lnf", seg_lnf, pool=self.graph_pool)
        self.coord.torch_seg("lmh", seg_lmh, pool=self.graph_pool)

    # ------------------------------------------------------------- capture
    def capture_names(self):
        names = list(self.coord._segments)
        eager_csv = _os.environ.get("M9CAP_EAGER", "")
        eager_csv = "ln1,proj,pre_attn" if self.partial else eager_csv
        skip = tuple(p + "_" for p in eager_csv.split(",") if p)
        return [n for n in names if not n.startswith(skip)]

    def capture(self):
        names = self.capture_names()
        ic_names = [n for n in names if self.coord.get(n).__class__.__name__ == "IcSegment"]
        torch_names = [n for n in names if n not in ic_names]
        # ic segments first, then torch (template order; no interleave)
        self.coord.capture(*ic_names)
        self.coord.capture(*torch_names)

    def states(self):
        return self.coord.states()

    def ready(self):
        return all(self.coord.get(n).state == "READY" for n in self.capture_names())

    def _run(self, name):
        seg = self.coord.get(name)
        if seg.state == "READY":
            seg.replay()
        else:
            self._fns[name]()          # partial-mode eager fallback (same math)

    # ------------------------------------------------------------- attention
    def _eager_attn(self, li):
        """EAGER paged attention, LEAN T=1 path — identical op sequence to
        _scores_out (bitwise; probe9-verified) minus the causal-mask
        construction (a T=1 decode row mask is all-zeros; x + 0.0 == x
        exactly in bf16/fp32, so skipping it is bitwise-neutral). Kept out
        of the graphs — F-L4b in-graph dynamic-indexing ban + F-M9-5 GEMM
        N-sensitivity makes a padded captured attention non-bitwise.

        L-roll: the per-step whole-table index_select gather is replaced by
        a rolling contiguous scratch (one 2 KB row copy per tensor per step;
        identical-bytes rebuild on table change)."""
        svc = self.svc
        ctx = svc.step_ctx
        pk, pv = svc.layer_views(li)
        b, o = ctx["slots"][0]
        # L-appbatch (cp-profile-8b iter 2): append write shape. The ic-backed
        # view's advanced-indexing setitem (pk[b, o] = row) dispatches through
        # the bridge's indexing path; a pre-sliced contiguous target + copy_
        # is the single strided-copy fast path (same bytes, same final pool
        # state — bitwise). The roll extend sources from k_rope_t/v2_t
        # directly instead of reading the pool back, so both writes run
        # concurrently (no read-after-write serialization).
        tgt_k = pk[b, o]
        tgt_v = pv[b, o]
        k_row = self.k_rope_t[li].view(1, self.KV, self.HD)[0]
        v_row = self.v2_t[li].view(1, self.KV, self.HD)[0]
        tgt_k.copy_(k_row)
        tgt_v.copy_(v_row)
        # view(1, KV, HD)[0] — a (KV, HD) full-token row; a (KV, HD) view
        # without the leading batch dim would index head 0 only and broadcast
        # it over all KV heads (F-M9-3 class, caught by probe).
        t1 = ctx["t0"] + 1
        table = ctx["table"]
        req = self._roll_req
        bs = svc.block_size
        kh = vh = None
        roll = self._roll.get(req)
        if roll is None or roll["table"] != table:
            # (re)open the request's roll bookkeeping on any table change
            # (first step after prefill, new block admitted, CoW, fork).
            if len(self._roll) > 4:          # small LRU; sequential serving
                self._roll.pop(next(iter(self._roll)))
            roll = {"table": list(table), "layers": {}}
            self._roll[req] = roll
        lr = roll["layers"].get(li)
        if lr is not None and lr["t"] + 1 == t1 and (t1 - 1) % bs == o:
            # unchanged table, contiguous step: extend this layer's scratch
            # from the rope rows directly (no pool read-back).
            lr["k"][t1 - 1].copy_(k_row)
            lr["v"][t1 - 1].copy_(v_row)
            lr["t"] = t1
            kh = lr["k"][:t1]
            vh = lr["v"][:t1]
        if kh is None:
            # (re)build THIS layer's scratch with the IDENTICAL gather bytes
            # the pre-lever path produced (same index_select, same slice).
            n = len(table)
            self._tbl_t[:n].copy_(_torch.tensor(table, dtype=_torch.int64))
            idx = self._tbl_t[:n]
            gk = _torch.index_select(pk, 0, idx).reshape(-1, self.KV, self.HD)
            gv = _torch.index_select(pv, 0, idx).reshape(-1, self.KV, self.HD)
            cap = max(gk.shape[0], t1)
            lr = {"t": t1,
                  "k": _torch.empty(cap, self.KV, self.HD,
                                   device=gk.device, dtype=gk.dtype),
                  "v": _torch.empty(cap, self.KV, self.HD,
                                   device=gv.device, dtype=gv.dtype)}
            lr["k"][:t1] = gk[:t1]
            lr["v"][:t1] = gv[:t1]
            roll["layers"][li] = lr
            kh = lr["k"][:t1]
            vh = lr["v"][:t1]
        qs = self.q_rope_t[li].view(1, 1, self.H, self.HD).transpose(1, 2)
        kr = kh.view(1, t1, self.KV, self.HD).transpose(1, 2)[:, :, None] \
            .expand(1, self.KV, self.H // self.KV, t1, self.HD) \
            .reshape(1, self.H, t1, self.HD)
        vr = vh.view(1, t1, self.KV, self.HD).transpose(1, 2)[:, :, None] \
            .expand(1, self.KV, self.H // self.KV, t1, self.HD) \
            .reshape(1, self.H, t1, self.HD)
        sc = _torch.matmul(qs, kr.transpose(2, 3)) * self.scale
        p = _F.softmax(sc, dim=-1, dtype=_torch.float32).to(qs.dtype)
        # L-stitch (cp-resume iter 3): the p@v GEMM writes DIRECTLY into the
        # fixed attn_out buffer (same GEMM, same shapes/strides, same bytes
        # — the fresh-tensor + copy_ pair is gone; one launch fewer per
        # layer). attn_out feeds the captured ic o_ segment through the
        # same fixed address as before.
        _torch.matmul(p, vr,
                      out=self.attn_out_t[li].view(1, self.H, 1, self.HD))

    # ------------------------------------------------------------- step
    def step(self, req, token_id):
        """One captured decode step for `req`; returns the logits torch row
        [1, vocab] (post-sync snapshot view — caller clones if kept)."""
        C = self._C
        self._roll_req = req   # L-roll: request identity for the scratch cache
        # L-stitch (cp-resume iter 3): the per-step head was 6 launches
        # (tok fill_ + embedding gather + embed copy_ + cos copy + sin copy
        # + sin_neg mul); it is now 2: the embed is a direct row copy of
        # weight row `token_id` (the same exact bytes the gather produced),
        # and one combined [cos | sin_neg] row copy into the fixed staged
        # buffer. No clone barrier is touched — all operands are plain
        # torch tensors on the torch device.
        self.h_t.copy_(self._wemb[int(token_id)])
        t = self.svc.seqlen[req]
        self._cs_buf.copy_(self._cs_tab[t].view(1, 1, 1, 2 * self.HD))

        self.svc.begin_request(req, 1)
        for li in range(self.L):
            self._run(f"ln1_{li}")
            self._run(f"proj_{li}")
            self._run(f"pre_attn_{li}")
            self._eager_attn(li)          # eager append + attention (lean)
            self._run(f"o_{li}")
            self._run(f"ln2_{li}")
            self._run(f"mlpa_{li}")
            self._run(f"act_{li}")
            self._run(f"mlpb_{li}")
        self._run("lnf")
        self._run("lmh")
        self.svc.commit(req, 1)
        # F-M8-P1-8: ONE ic-side barrier per decode step (qwen3.py precedent);
        # torch.cuda.synchronize alone does not cover ic streams.
        self._ctx.sync_stream()
        _torch.cuda.synchronize()
        return self.logits_t
