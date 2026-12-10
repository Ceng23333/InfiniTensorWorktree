# SPDX-License-Identifier: Apache-2.0
"""M9-P3: CAPTURED paged decoder for the M8 vendored model.

Ports the L4b-proven CapturedStaticDecoder shape
(infinitorch/hf/models/qwen3.py) to the M8 paged service:

  per layer (stream order, L3 contract — never reordered), iter-4b
  torch-only whole-layer graphs (probe2a positive control: torch-only
  closures replay bitwise; mixed torch+ic closures corrupt):
    pre_{li}    ONE torch CUDA graph: ln1 -> proj -> pre_attn, where the
                q/k/v GEMMs are TORCH matmuls on the same (in,out) wT
                weight copies (pre-transposed OUTSIDE the graph)
    EAGER       KV append into the roll + paged attention (L4b rule)
    post_{li}   ONE torch CUDA graph: o -> ln2 -> mlpa -> act -> mlpb
                (torch matmul o/down GEMM + torch residual adds)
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
        self.cos_step = _torch.zeros(1, 1, 1, HD, device=self.torch_dev,
                                     dtype=_torch.bfloat16)
        self.sin_step = _torch.zeros(1, 1, 1, HD, device=self.torch_dev,
                                     dtype=_torch.bfloat16)
        inv = self.layers[0].self_attn.rotary_emb.inv_freq.to(self.torch_dev)
        pos = _torch.arange(4096 * 2, device=self.torch_dev).float()
        tab = _torch.cat((pos[:, None] * inv[None, :],
                          pos[:, None] * inv[None, :]), -1)
        self.cos_tab = tab.cos().to(_torch.bfloat16)
        self.sin_tab = tab.sin().to(_torch.bfloat16)
        self._HD2 = HD // 2
        self._negsign = _torch.cat(
            (_torch.full((1, 1, 1, self._HD2), -1.0, device=self.torch_dev,
                         dtype=_torch.bfloat16),
             _torch.ones((1, 1, 1, self._HD2), device=self.torch_dev,
                         dtype=_torch.bfloat16)), dim=-1)
        self._sin_neg_buf = _torch.empty(1, 1, 1, HD, device=self.torch_dev,
                                         dtype=_torch.bfloat16)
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
        self.mlp_out_t = [b.to_torch() for b in self.mlp_out]
        self.o_out_t = [b.to_torch() for b in self.o_out]
        self.lnf = mk(1, c.hidden_size)
        self.lnf_t = self.lnf.to_torch()

        # weights (iter-4b): torch-only whole-layer graphs. The ic GEMM
        # segments are replaced by torch matmuls on the SAME (in, out) wT
        # copies; the pre-transposed CONTIGUOUS torch copies are built
        # OUTSIDE any recorded graph. Probe2a control proved torch CUDA
        # graphs replay bitwise for torch-only closures (mixed torch+ic is
        # what corrupts), so the layer graphs are now torch-only end to end.
        self._wqkv, self._wo, self._wg, self._wu, self._wd = [], [], [], [], []
        for l in self.layers:
            wq = l.self_attn.q_proj.weight.t().contiguous()
            wk = l.self_attn.k_proj.weight.t().contiguous()
            wv = l.self_attn.v_proj.weight.t().contiguous()
            self._wqkv.append((wq, wk, wv))
            self._wo.append(l.self_attn.o_proj.weight.t().contiguous())
            self._wg.append(l.mlp.gate_proj.weight.t().contiguous())
            self._wu.append(l.mlp.up_proj.weight.t().contiguous())
            self._wd.append(l.mlp.down_proj.weight.t().contiguous())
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
                # torch matmuls on the (in,out) wT copies — HF-native GEMM
                _torch.matmul(self.ln1_t[li], wq, out=self.q2_t[li])
                _torch.matmul(self.ln1_t[li], wk, out=self.k2_t[li])
                _torch.matmul(self.ln1_t[li], wv, out=self.v2_t[li])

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
                _torch.matmul(self.attn_out_t[li], wo, out=self.o_out_t[li])
                self.h_t.add_(self.o_out_t[li])  # residual

            def seg_ln2(li=li, w=self._wln2[li]):
                xf = self.h_t.float()
                out = w * (xf * _torch.rsqrt(
                    xf.pow(2).mean(-1, keepdim=True) + eps)).to(_torch.bfloat16)
                self.ln2_t[li].copy_(out)

            def seg_mlpa(li=li, wg=self._wg[li], wu=self._wu[li]):
                _torch.matmul(self.ln2_t[li], wg, out=self.gate_t[li])
                _torch.matmul(self.ln2_t[li], wu, out=self.up_t[li])

            def seg_act(li=li):
                # torch kernel == eager Qwen2MLP: F.silu(gate) * up
                h = _F.silu(self.gate_t[li]) * self.up_t[li]
                self.act_t[li].copy_(h)

            def seg_mlpb(li=li, wd=self._wd[li]):
                _torch.matmul(self.act_t[li], wd, out=self.mlp_out_t[li])
                self.h_t.add_(self.mlp_out_t[li])  # residual

            # iter-4b: torch-only WHOLE-LAYER graphs — two segments per
            # layer (KV-append/attention stays EAGER between them, L4b):
            #   pre_{li}  = ln1 -> proj -> pre_attn
            #   post_{li} = o -> ln2 -> mlpa -> act -> mlpb
            # 36 hcGraphLaunch/step expected (2*16 layers + lnf + lmh)
            # instead of ~290, and zero intra-layer torch<->ic boundaries.
            # NOTE: the stage closures MUST be bound via default args — as
            # free variables they would resolve to the LAST loop iteration's
            # functions (classic late-binding; every seg_* already binds its
            # own li/weights as defaults, but the NAME seg_o itself is an
            # __init__ local rebound each iteration).
            def seg_pre(li=li, f_ln1=seg_ln1, f_proj=seg_proj,
                        f_pa=seg_pre_attn):
                f_ln1()
                f_proj()
                f_pa()

            def seg_post(li=li, f_o=seg_o, f_ln2=seg_ln2, f_mlpa=seg_mlpa,
                         f_act=seg_act, f_mlpb=seg_mlpb):
                f_o()
                f_ln2()
                f_mlpa()
                f_act()
                f_mlpb()

            self._fns[f"pre_{li}"] = seg_pre
            self._fns[f"post_{li}"] = seg_post
            if not hasattr(self, "_parts"):
                self._parts = {}
            self._parts[f"o_{li}"] = seg_o
            self._parts[f"ln2_{li}"] = seg_ln2
            self._parts[f"mlpa_{li}"] = seg_mlpa
            self._parts[f"act_{li}"] = seg_act
            self._parts[f"mlpb_{li}"] = seg_mlpb
            self.coord.torch_seg(f"pre_{li}", seg_pre, pool=self.graph_pool)
            self.coord.torch_seg(f"post_{li}", seg_post, pool=self.graph_pool)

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
        if ic_names:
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
        ao = _torch.matmul(p, vr)                      # (1, H, 1, HD)
        self.attn_out_t[li].copy_(ao.reshape(1, self.H * self.HD))

    # ------------------------------------------------------------- step
    def step(self, req, token_id):
        """One captured decode step for `req`; returns the logits torch row
        [1, vocab] (post-sync snapshot view — caller clones if kept)."""
        C = self._C
        self._roll_req = req   # L-roll: request identity for the scratch cache
        self.tok_t.fill_(int(token_id))
        # eager embed == VocabParallelEmbedding (F.embedding gather)
        self.h_t.copy_(_F.embedding(self.tok_t, self._wemb))
        t = self.svc.seqlen[req]
        self.cos_step.copy_(self.cos_tab[t:t + 1].view(1, 1, 1, self.HD))
        self.sin_step.copy_(self.sin_tab[t:t + 1].view(1, 1, 1, self.HD))
        # L4b: sin_neg written IN PLACE into the fixed buffer the captured
        # pre_attn graphs baked.
        _torch.mul(self.sin_step, self._negsign, out=self._sin_neg_buf)

        self.svc.begin_request(req, 1)
        for li in range(self.L):
            self._run(f"pre_{li}")
            self._eager_attn(li)          # eager append + attention (lean)
            self._run(f"post_{li}")
        self._run("lnf")
        self._run("lmh")
        self.svc.commit(req, 1)
        # F-M8-P1-8: ONE ic-side barrier per decode step (qwen3.py precedent);
        # torch.cuda.synchronize alone does not cover ic streams.
        self._ctx.sync_stream()
        _torch.cuda.synchronize()
        return self.logits_t
