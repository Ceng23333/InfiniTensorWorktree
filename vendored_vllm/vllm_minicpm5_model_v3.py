# SPDX-License-Identifier: Apache-2.0
# Vendored from the C610 dl-vllm image's /opt/vllm_minicpm5/vllm_minicpm5/
# model.py (MiniCPM5 MoE for vLLM v0.21.0) — the M8 shim-v3 edition
# (vendored_vllm/minicpm5_vllm_orig.py is the pristine copy). Same class
# structure, names and forward signatures; engine components come from
# vllm_compat_v3 (shim-v3 facade). MoE is implemented correctness-first on
# the bridge tier (per-expert loop, intermediate-split TP), recording the
# classes the M2 NI TODO locked; ic-kernel ports are the perf follow-up.
"""Inference-only MiniCPM5 MoE model compatible with HuggingFace weights (shim path)."""

from collections.abc import Iterable

import math as _math

import torch as _torch  # bridge math
import torch.nn.functional as _F

import infinitorch as torch
from infinitorch import from_torch
from infinitorch import nn

from vllm_compat_v3 import (
    AttentionType,
    Attention as AttentionShim,
    AutoWeightsLoader,
    CacheConfig,
    IntermediateTensors,
    Linear,
    LocalArgmaxMixin,
    LogitsProcessor,
    PPMissingLayer,
    ParallelLMHead,
    QuantizationConfig,
    RMSNorm,
    RowParallelLinear,
    SupportsLoRA,
    SupportsPP,
    VllmConfig,
    VocabParallelEmbedding,
    extract_layer_index,
    get_pp_group,
    get_rope,
    get_tensor_model_parallel_world_size,
    init_logger,
    maybe_prefix,
)

logger = init_logger(__name__)

tp_size = get_tensor_model_parallel_world_size()


class Qwen2MLP(nn.Module):
    """Dense MLP semantics with HF-named projections (TP edition is bound
    harness-side via mod.Qwen2MLP = TPQwen2MLP, same as the qwen3 vendored
    file). Used for the first-k dense layers AND the MoE shared expert."""

    def __init__(self, hidden_size, intermediate_size, hidden_act="silu",
                 quant_config=None, prefix=""):
        super().__init__()
        self._dbg_tag = prefix or ""
        self.gate_proj = Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        gate = self.gate_proj(x).to_torch().clone()
        up = self.up_proj(x).to_torch().clone()
        h = _F.silu(gate) * up
        import os as _os
        if _os.environ.get("M3DBG2") == "1" and "layers.0." in self._dbg_tag:
            try:
                print(f"[M3DBG2] qwen2mlp L0 gate absmax={gate.abs().max().item():.4g} "
                      f"up absmax={up.abs().max().item():.4g} "
                      f"hh absmax={h.abs().max().item():.4g} shape={tuple(h.shape)}", flush=True)
            except Exception:
                pass
        out = self.down_proj(from_torch(h.contiguous()))
        if _os.environ.get("M3DBG2") == "1" and "layers.0." in self._dbg_tag:
            try:
                _o = out[0] if isinstance(out, tuple) else out
                _o = _o.to_torch().detach().float()
                print(f"[M3DBG2] qwen2mlp L0 out absmax={_o.abs().max().item():.4g} "
                      f"std={_o.std().item():.4g} tuple={isinstance(out, tuple)}", flush=True)
            except Exception:
                pass
        return out


MiniCPM5MoEMLP = Qwen2MLP  # original class name (dense/shared expert MLP)


class RouterGate(nn.Module):
    """HF TopkRouter semantics (modeling_minicpm.py L108-152): fp32 logits
    (no bias), scores = sigmoid(logits), choice = scores + e_score_correction_bias,
    top-k over choice, weights = scores.gather(choice) -> norm (denominator
    +1e-20) -> * routed_scaling_factor. Replicated on every rank (n_group=1
    per the config class default — the group mask is a no-op, plain top-k)."""

    def __init__(self, hidden_size, n_routed_experts, prefix=""):
        super().__init__()
        dev = _torch.device("cuda") if _torch.cuda.is_available() \
            else _torch.device("cpu")
        self.weight = _torch.empty(n_routed_experts, hidden_size,
                                   dtype=_torch.bfloat16, device=dev)
        self.e_score_correction_bias = _torch.zeros(
            n_routed_experts, dtype=_torch.float32, device=dev)

    def forward(self, x_torch):
        logits = x_torch.to(_torch.float32) @ self.weight.to(_torch.float32).T
        scores = logits.sigmoid()
        choice = scores + self.e_score_correction_bias.to(_torch.float32)
        return scores, choice  # fp32 [T, n_routed_experts]


class SharedExpertShim(nn.Module):
    """The minicpm5 shared expert is a DENSE MLP — served through the same
    correctly-marked col/row modules as the routed experts (the patched
    Qwen2MLP targets the layer-0 dense MLP whose dims match _TP_INTER_TOTAL)."""

    def __init__(self, hidden_size, inter_full):
        super().__init__()
        inter_local = max(1, inter_full // tp_size)
        self.gate_proj = Linear(hidden_size, inter_local, bias=False)
        self.gate_proj._tp_shard = ("col",)
        self.gate_proj._ckpt_out_total = inter_full
        self.up_proj = Linear(hidden_size, inter_local, bias=False)
        self.up_proj._tp_shard = ("col",)
        self.up_proj._ckpt_out_total = inter_full
        self.down_proj = RowParallelLinear(inter_full, hidden_size, bias=False)

    def forward(self, x_ic):
        # P22 (2026-12-15): materialize (clone) each facade output BEFORE the
        # next bridge call — the allocator recycles the previous output's
        # device buffer, so without clones `u` aliases `g` and
        # h = silu(g)*u pairs the up-values against themselves (the L1
        # shared branch read 1.77x the true mass; the routed experts were
        # corrupted identically). Same discipline as TPQwen2MLP/the M8
        # materialize fixes.
        g = self.gate_proj(x_ic).to_torch().clone()
        u = self.up_proj(x_ic).to_torch().clone()
        import os as _os
        if _os.environ.get("M3SHD") == "1" and getattr(self, "_shd_once", 0) == 0:
            self._shd_once = 1
            try:
                import torch.distributed as _td
                _rk = _td.get_rank() if _td.is_initialized() else 0
                _h0 = _F.silu(g) * u
                print(f"[M3SHD] shared r{_rk} x0={x_ic.to_torch().detach().float().cpu()[0, :4].tolist()} "
                      f"g absmax={g.abs().max().item():.4g} g0={g[0, :4].tolist()} "
                      f"u absmax={u.abs().max().item():.4g} "
                      f"h absmax={_h0.abs().max().item():.4g} h0={_h0[0, :4].tolist()}", flush=True)
            except Exception as _e:
                print(f"[M3SHD] shared dbg failed: {_e}", flush=True)
        h = _F.silu(g) * u
        return self.down_proj(from_torch(h.contiguous()))[0]


class ExpertMLPShim(nn.Module):
    """One routed expert, intermediate-split across TP. TPLinear sniffs the
    kind against the global _TP_INTER_TOTAL (the dense 8192) — wrong for the
    512-dim experts — so the markers are stamped EXPLICITLY here: col Linears
    constructed LOCAL out with _ckpt_out_total = inter_full; down as
    RowParallelLinear over the FULL in (self-reducing). Checkpoint keys map
    1:1: experts.{M}.gate_proj.weight / up_proj / down_proj."""

    def __init__(self, hidden_size, inter_full):
        super().__init__()
        inter_local = max(1, inter_full // tp_size)
        self.gate_proj = Linear(hidden_size, inter_local, bias=False)
        self.gate_proj._tp_shard = ("col",)
        self.gate_proj._ckpt_out_total = inter_full
        self.up_proj = Linear(hidden_size, inter_local, bias=False)
        self.up_proj._tp_shard = ("col",)
        self.up_proj._ckpt_out_total = inter_full
        self.down_proj = RowParallelLinear(inter_full, hidden_size, bias=False)


class MiniCPM5MoESparseMoeBlockShim(nn.Module):
    """Correctness-first MoE: fp32 sigmoid+bias router -> top-k -> per-expert
    bridge loop over the local intermediate halves -> weighted accumulate ->
    ONE TP reduce for the routed output (the shared expert reduces inside
    its own RowParallel down). Classes recorded per the M2 NI TODO:
    router / experts(grouped_gemm) / dispatch are IMPLEMENTED here."""

    def __init__(self, vllm_config, prefix=""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        hidden = int(config.hidden_size)
        self.n_routed_experts = int(config.n_routed_experts)
        self.n_shared_experts = int(getattr(config, "n_shared_experts", 0) or 0)
        self.top_k = int(config.num_experts_per_tok)
        # TP editions take FULL dims and split internally (attention passes
        # LOCAL — different convention, see MiniCPM5MoEAttention).
        inter_full = int(config.moe_intermediate_size)
        self.routed_scaling_factor = float(
            getattr(config, "routed_scaling_factor", 1.0) or 1.0)
        self.norm_topk = bool(getattr(config, "norm_topk_prob", True))
        self.hidden_size = hidden

        self.gate = RouterGate(hidden, self.n_routed_experts, prefix=f"{prefix}.gate")
        import os as _os_d
        self._dbg_on = (_os_d.environ.get("M3DBG2") == "1"
                        and "layers.1." in (prefix or ""))
        self.experts = nn.ModuleList([
            ExpertMLPShim(hidden, inter_full)
            for _ in range(self.n_routed_experts)
        ])
        if self.n_shared_experts > 0:
            shared_inter = inter_full * self.n_shared_experts
            self.shared_experts = SharedExpertShim(hidden, shared_inter)
        else:
            self.shared_experts = None

    def _routed(self, x_t, topk_w, topk_i):
        """HF MiniCPM5MoE.moe(): experts run bf16; accumulate into an fp32
        buffer (zeros dtype = topk_weights dtype) via weighted index_add_.
        x_t bf16 [T, H]."""
        import os as _osr
        _ys = {} if (_osr.environ.get("M3SHD") == "1"
                     and getattr(self, "_dbg_n", 0) == 1) else None
        acc = _torch.zeros(x_t.shape[0], self.hidden_size,
                           dtype=_torch.float32, device=x_t.device)
        _dbg2 = getattr(self, "_dbg_on", False)
        _e_max = {}
        flat_i = topk_i.reshape(-1)
        flat_w = topk_w.reshape(-1)
        kk = topk_i.shape[1]
        # P15 (2026-12-14): visit experts in SORTED id order — bf16 topk
        # tie-breaking can differ between TP ranks, and the per-expert
        # RowParallel all-reduces are collective: mismatched visitation
        # order pairs WRONG rank partials (nondeterministic explosions and
        # subtle corruption; qwen3 has no expert loop, so it never hit it).
        for e in sorted(topk_i.unique().tolist()):
            sel = (topk_i == e).nonzero(as_tuple=False)  # [n, 2] (token, slot)
            toks = sel[:, 0]
            xs = x_t[toks]
            expert = self.experts[e]
            # P22: materialize g/u before the next bridge call (u otherwise
            # aliases g's recycled output buffer — h pairs up-values with
            # themselves; see SharedExpertShim.forward).
            g = expert.gate_proj(from_torch(xs)).to_torch().clone()
            u = expert.up_proj(from_torch(xs)).to_torch().clone()
            h = _F.silu(g) * u
            y = expert.down_proj(from_torch(h))[0].to_torch()
            # P23a: materialize the AR output before index_add_ — the read
            # must not race the collective's write across streams.
            y = y.clone()
            if _ys is not None:
                _ys[int(e)] = y.detach().float().cpu().clone()
            if _dbg2 and e == 3:
                import os as _os3
                if _os3.environ.get("M3SHD") == "1" and getattr(self, "_shd_e3", 0) == 0:
                    self._shd_e3 = 1
                    self._shd_e3_y = y.detach().float().cpu().clone()
                    try:
                        import torch.distributed as _td3
                        _rk3 = _td3.get_rank() if _td3.is_initialized() else 0
                        print(f"[M3SHD] e3 r{_rk3} xs0={xs[0, :4].tolist()} "
                              f"g absmax={g.abs().max().item():.4g} g0={g[0, :4].tolist()} "
                              f"u absmax={u.abs().max().item():.4g} "
                              f"h absmax={h.abs().max().item():.4g} h0={h[0, :4].tolist()} "
                              f"y absmax={y.abs().max().item():.4g} y0={y[0, :4].tolist()}", flush=True)
                    except Exception as _e4:
                        print(f"[M3SHD] e3 dbg failed: {_e4}", flush=True)
            if _dbg2:
                _e_max[int(e)] = float(y.abs().max().item())
            w = topk_w[toks, sel[:, 1]].unsqueeze(-1)
            acc.index_add_(0, toks, (y.to(_torch.float32) * w).to(acc.dtype))
        if _dbg2 and _e_max:
            _top3 = sorted(_e_max.items(), key=lambda kv: -kv[1])[:3]
            print(f"[M3DBG2] routed ymax top3={[(e, round(v, 3)) for e, v in _top3]} over {len(_e_max)} experts", flush=True)
        if _ys is not None:
            self._shd_ys = _ys
        return acc

    def forward(self, hidden_states_ic):
        x_t = hidden_states_ic.to_torch().clone()
        is_1d = x_t.dim() == 1
        if is_1d:
            x_t = x_t.view(1, -1)
        scores, choice = self.gate.forward(x_t)
        import os as _os
        _dbg = (_os.environ.get("M3DBG2") == "1" and getattr(self, "_dbg_on", False))
        if _dbg:
            _n = getattr(self, "_dbg_n", 0)
            self._dbg_n = _n + 1
            if _n < 3:
                try:
                    _s = scores.detach().float()
                    print(f"[M3DBG2] moe#{_n} scores mean={_s.mean().item():.4f} max={_s.max().item():.4f} bias_sum={float(self.gate.e_score_correction_bias.sum().item()):.4f}", flush=True)
                except Exception as _e:
                    print(f"[M3DBG2] moe dump failed: {_e}", flush=True)
            if _n == 0:
                try:
                    for tag, m in (("e3.g", self.experts[3].gate_proj),
                                   ("e3.u", self.experts[3].up_proj),
                                   ("e3.d", self.experts[3].down_proj),
                                   ("sh.g", self.shared_experts.gate_proj),
                                   ("sh.u", self.shared_experts.up_proj),
                                   ("sh.d", self.shared_experts.down_proj)):
                        _w = m.weight if isinstance(m.weight, _torch.Tensor) \
                            else m.weight.to_torch()
                        _wf = _w.detach().float()
                        print(f"[M3DBG2] loaded {tag} shape={tuple(_wf.shape)} absmax={_wf.abs().max().item():.4g} std={_wf.std().item():.4g}", flush=True)
                except Exception as _e:
                    print(f"[M3DBG2] loaded-w dump failed: {_e}", flush=True)
        topk_i = _torch.topk(choice, k=self.top_k, dim=-1, sorted=False)[1]
        topk_w = scores.gather(1, topk_i)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
        topk_w = topk_w * self.routed_scaling_factor
        # P15b (2026-12-14): bf16 score matmuls can differ in the last bits
        # across the two rank CARDS, so topk tie flips can give DIFFERENT
        # expert SETS per rank — the per-expert RowParallel all-reduces are
        # collective and would pair mismatched partials (nondeterministic
        # explosions; P15's sorted order alone does not fix set flips).
        # Rank 0's routing is authoritative: broadcast (ids, weights).
        import torch.distributed as _td
        if _td.is_initialized() and _td.get_world_size() > 1:
            _ti = topk_i.contiguous()
            _tw = topk_w.contiguous()
            _td.broadcast(_ti, src=0)
            _td.broadcast(_tw, src=0)
            topk_i, topk_w = _ti, _tw
        if _dbg and getattr(self, "_dbg_n", 0) <= 3:
            try:
                _w = topk_w.detach().float()
                print(f"[M3DBG2] moe#{getattr(self, '_dbg_n', 0)-1} topk_i={topk_i.tolist()[:4]} topk_w={ [round(x, 3) for x in _w.tolist()[0][:4]] }", flush=True)
            except Exception:
                pass
        routed = self._routed(x_t, topk_w, topk_i)
        # no extra TP reduce: each expert's RowParallel down self-reduces, so
        # `routed` (fp32, like the HF reference) is the full MoE output.
        # P21 (2026-12-15): the shared expert MUST consume the same owned
        # snapshot as the routed loop (HF passes the identical tensor to
        # both branches). Passing the original facade here hands the bridge
        # a tensor whose device storage the allocator can recycle during
        # the ~109 expert crossings — the shared branch then computes on
        # recycled bytes (observed: L1 shared read 1.77x the true mass
        # with wrong values while its input fingerprint verified clean).
        shared = self.shared_experts(
            from_torch(x_t.contiguous())).to_torch().to(_torch.float32)
        if _dbg and getattr(self, "_dbg_n", 0) == 1:
            try:
                _r = routed.detach().float().cpu()
                _s = shared.detach().float().cpu()
                print(f"[M3DBG2] L1 split routed_absmax={_r.abs().max().item():.4g} "
                      f"shared_absmax={_s.abs().max().item():.4g} "
                      f"x_absmax={x_t.abs().max().item():.4g} "
                      f"routed00={_r[0, :4].tolist()}", flush=True)
            except Exception:
                pass
            if _os.environ.get("M3SHD") == "1":
                try:
                    import torch.distributed as _td2
                    _rk = _td2.get_rank() if _td2.is_initialized() else 0

                    def _wm(m):
                        _mw = m.weight
                        _t = (_mw if isinstance(_mw, _torch.Tensor)
                              else _mw.to_torch()).detach()
                        return _t.float().cpu().clone()

                    _pl = {"x": x_t.detach().float().cpu().clone(),
                           "shared_out": _s.clone(),
                           "routed_out": _r.clone(),
                           "topk_i": topk_i.detach().cpu().clone(),
                           "topk_w": topk_w.detach().float().cpu().clone(),
                           "sh_g": _wm(self.shared_experts.gate_proj),
                           "sh_u": _wm(self.shared_experts.up_proj),
                           "sh_d": _wm(self.shared_experts.down_proj),
                           "e3_g": _wm(self.experts[3].gate_proj),
                           "e3_u": _wm(self.experts[3].up_proj),
                           "e3_d": _wm(self.experts[3].down_proj),
                           "e3_y": getattr(self, "_shd_e3_y", None),
                           "ys": getattr(self, "_shd_ys", None),
                           "rank": _rk}
                    _torch.save(_pl, f"/tmp/m3shd_r{_rk}.pt")
                    print(f"[M3SHD] rank {_rk} saved sh_g={tuple(_pl['sh_g'].shape)} "
                          f"e3_g={tuple(_pl['e3_g'].shape)}", flush=True)
                except Exception as _e2:
                    print(f"[M3SHD] save failed: {_e2}", flush=True)
        out = (routed + shared).to(x_t.dtype)
        out = from_torch(out.contiguous())
        return out.view(-1) if is_1d else out


class MiniCPM5Rotary(nn.Module):
    """HF MiniCPM5MoERotaryEmbedding + transformers longrope (modeling_rope_
    utils _compute_longrope_parameters + longrope_frequency_update), ported:
    per-dimension short/long factor rescale of the theta base frequencies;
    long branch activates when seq_len > original_max_position_embeddings
    (our decode stays <=131072 -> short branch); attention_scaling = 1.0 at
    factor <= 1.0 (131072/131072). forward(positions, q, k) with flat
    [T, H*D] q/k — the vendored convention."""

    def __init__(self, rope_scaling, head_dim, max_position):
        super().__init__()
        rp = dict(rope_scaling or {})
        self.base = float(rp.get("rope_theta", 10000.0))
        self.dim = head_dim
        self.original_max = int(rp.get("original_max_position_embeddings",
                                       max_position))
        self.long_factor = [float(x) for x in rp.get("long_factor", [])]
        self.short_factor = [float(x) for x in rp.get("short_factor", [])]
        factor = float(rp.get("factor", max_position / self.original_max))
        if factor <= 1.0:
            self.attention_scaling = 1.0
        else:
            self.attention_scaling = (1.0 + _math.log(factor)
                                      / _math.log(self.original_max)) ** 0.5

    def _inv_freq(self, seq_len, device):
        ext = (self.long_factor if seq_len > self.original_max
               else self.short_factor)
        ext_t = _torch.tensor(ext, dtype=_torch.float32, device=device)
        shape = _torch.arange(0, self.dim, 2, dtype=_torch.int64,
                              device=device).float() / self.dim
        return 1.0 / (ext_t * self.base ** shape)

    def forward(self, positions, q, k):
        pos = positions if isinstance(positions, _torch.Tensor) \
            else positions.to_torch()
        pos = pos.to(_torch.long).reshape(-1)
        seq_len = (int(pos.max()) + 1) if pos.numel() else 1
        inv_freq = self._inv_freq(seq_len, pos.device)
        freqs = pos[:, None].to(_torch.float32) * inv_freq[None, :]
        emb = _torch.cat((freqs, freqs), dim=-1)
        cos = (emb.cos() * self.attention_scaling)[:, None, :]
        sin = (emb.sin() * self.attention_scaling)[:, None, :]

        def apply(x):
            xt = x if isinstance(x, _torch.Tensor) else x.to_torch()
            T, flat = xt.shape[0], xt.shape[-1]
            H = flat // self.dim
            xh = xt.view(T, H, self.dim)
            x1, x2 = xh[..., :self.dim // 2], xh[..., self.dim // 2:]
            rot = _torch.cat((-x2, x1), dim=-1)              # HF rotate_half
            o = xh * cos.to(xt.dtype) + rot * sin.to(xt.dtype)
            return o.reshape(xt.shape).clone()   # materialize (F-M8-P1-3)

        return apply(q), apply(k)


class MiniCPM5MoEAttention(nn.Module):
    """GQA with gated attention: checkpoint q_proj packs per-head [q | gate]
    (2x heads x head_dim rows, head-major) -> contiguous column split keeps
    whole heads per rank; fp32 sigmoid gate after attention."""

    def __init__(self, hidden_size, num_heads, num_kv_heads, rope_parameters,
                 max_position=131072, head_dim=None, qkv_bias=False,
                 use_gated_attention=True, cache_config=None,
                 quant_config=None, prefix="", rms_norm_eps=1e-06):
        super().__init__()
        self.hidden_size = hidden_size
        self.total_num_heads = num_heads
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim or (hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.use_gated_attention = use_gated_attention

        if use_gated_attention:
            self.q_proj = Linear(hidden_size,
                                 self.num_heads * self.head_dim * 2, bias=qkv_bias)
            self.k_proj = Linear(hidden_size, self.num_kv_heads * self.head_dim,
                                 bias=qkv_bias)
            self.v_proj = Linear(hidden_size, self.num_kv_heads * self.head_dim,
                                 bias=qkv_bias)
        else:
            self.q_proj = Linear(hidden_size, self.q_size, bias=qkv_bias)
            self.k_proj = Linear(hidden_size, self.kv_size, bias=qkv_bias)
            self.v_proj = Linear(hidden_size, self.kv_size, bias=qkv_bias)
        self.qkv_proj = None

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim, hidden_size, bias=False)

        self.rotary_emb = MiniCPM5Rotary(rope_parameters, head_dim=self.head_dim,
                                         max_position=max_position)
        self.attn = AttentionShim(
            self.num_heads, self.head_dim, self.scaling,
            num_kv_heads=self.num_kv_heads, cache_config=cache_config,
            quant_config=quant_config, prefix=f"{prefix}.attn",
            attn_type=AttentionType.DECODER)
        import os as _os
        self._dbg_on = (_os.environ.get("M3DBG2") == "1"
                        and "layers.0." in (prefix or ""))
        self._dbg_tag = prefix or ""

    def forward(self, positions, hidden_states):
        T = hidden_states.to_torch().shape[0]
        q_gate = self.q_proj(hidden_states).to_torch().clone()
        if self.use_gated_attention:
            q_gate = q_gate.view(T, self.num_heads, 2 * self.head_dim)
            q = q_gate[:, :, :self.head_dim].reshape(T, self.q_size).contiguous()
            gate = q_gate[:, :, self.head_dim:].reshape(T, self.q_size).contiguous()
        else:
            q = q_gate
            gate = None
        k = self.k_proj(hidden_states).to_torch().clone()
        v = self.v_proj(hidden_states).to_torch().clone()
        q, k = self.rotary_emb(positions, q, k)
        import os as _os
        if _os.environ.get("M3DBG2") == "1":
            _n = getattr(self, "_dbg_n", 0)
            self._dbg_n = _n + 1
            if _n == 0:
                try:
                    _q = q.detach().float().cpu()
                    _g = _torch.sigmoid(gate).detach().float().cpu()
                    print(f"[M3DBG2] attnL {self._dbg_tag} q_std={_q.std().item():.4f} gatesig mean={_g.mean().item():.4f} min={_g.min().item():.4f} max={_g.max().item():.4f}", flush=True)
                except Exception as _e:
                    print(f"[M3DBG2] attn dump failed: {_e}", flush=True)
        attn_output = self.attn(q, k, v).to_torch().clone()
        if _os.environ.get("M3DBG2") == "1" and getattr(self, "_dbg_n", 0) == 1:
            try:
                _ao = attn_output.detach().float().cpu()
                print(f"[M3DBG2] attnL {self._dbg_tag} OUT absmax={_ao.abs().max().item():.4g} std={_ao.std().item():.4g}", flush=True)
            except Exception:
                pass
        # M3-ZERO-ATTN experiment: the stock oracle's post-gate attention is
        # EXACTLY zero (sigmoid underflow — trained-closed gates). Env-gated
        # replication to test whether the shim's tiny attention leakage is
        # the coherence corruptor.
        if _os.environ.get("M3_ZERO_ATTN") == "1":
            attn_output = _torch.zeros_like(attn_output)
        if gate is not None:
            attn_output = attn_output * _torch.sigmoid(gate)
        output, _ = self.o_proj(from_torch(attn_output.contiguous()))
        return output


class MiniCPM5MoEDecoderLayer(nn.Module):
    def __init__(self, config, vllm_config, prefix=""):
        super().__init__()
        cache_config = getattr(vllm_config, "cache_config", None)
        quant_config = vllm_config.quant_config
        self.hidden_size = int(config.hidden_size)
        max_position = int(getattr(config, "max_position_embeddings", 131072))
        layer_idx = extract_layer_index(prefix)
        first_k = int(getattr(config, "first_k_dense_replace", 0) or 0)
        use_gated = bool(getattr(config, "use_gated_attention", True))

        self.self_attn = MiniCPM5MoEAttention(
            hidden_size=self.hidden_size,
            num_heads=int(config.num_attention_heads),
            num_kv_heads=int(config.num_key_value_heads),
            rope_parameters=dict(getattr(config, "rope_scaling", {}) or {}),
            max_position=max_position,
            head_dim=getattr(config, "head_dim", None),
            qkv_bias=bool(getattr(config, "attention_bias", False)),
            use_gated_attention=use_gated,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            rms_norm_eps=float(getattr(config, "rms_norm_eps", 1e-06)),
        )
        if layer_idx >= first_k:
            self.mlp = MiniCPM5MoESparseMoeBlockShim(
                vllm_config=vllm_config, prefix=f"{prefix}.mlp")
        else:
            self.mlp = Qwen2MLP(
                hidden_size=self.hidden_size,
                intermediate_size=int(config.intermediate_size),
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
        self.input_layernorm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(self.hidden_size,
                                                eps=config.rms_norm_eps)
        self._dbg_tag = prefix

    def forward(self, positions, hidden_states, residual):
        import os as _os
        _dbg1 = _os.environ.get("M3DBG2") == "1"
        _n = getattr(self, "_dbg_n", 0)
        if _dbg1:
            self._dbg_n = _n + 1
        if _dbg1 and _n == 0:
            try:
                _he = hidden_states.to_torch().detach().float().cpu()
                _re = (residual.to_torch().detach().float().cpu()
                       if residual is not None else None)
                print(f"[M3DBG2] dlayer {self._dbg_tag} ENTRY hidden std={_he.std().item():.4g} absmax={_he.abs().max().item():.4g} "
                      f"h0={_he[0, :4].tolist()} "
                      f"residual={'None' if _re is None else format(_re.std().item(), '.4g') + '/' + format(_re.abs().max().item(), '.4g') + ' r0=' + str([round(v, 4) for v in _re[0, :4].tolist()])}", flush=True)
            except Exception:
                pass
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        if _dbg1 and _n == 0:
            try:
                _hl = hidden_states.to_torch().detach().float().cpu()
                print(f"[M3DBG2] dlayer {self._dbg_tag} ATTNIN std={_hl.std().item():.4g} absmax={_hl.abs().max().item():.4g} x0={_hl[0, :4].tolist()}", flush=True)
            except Exception:
                pass
        hidden_states = self.self_attn(positions=positions,
                                       hidden_states=hidden_states)
        if _dbg1 and _n == 0:
            try:
                _a = hidden_states.to_torch().detach().float().cpu()
                print(f"[M3DBG2] dlayer {self._dbg_tag} attn absmax={_a.abs().max().item():.4g} std={_a.std().item():.4g}", flush=True)
            except Exception:
                pass
        hidden_states, residual = self.post_attention_layernorm(hidden_states,
                                                                residual)
        if _dbg1 and _n == 0:
            try:
                _mi = hidden_states.to_torch().detach().float().cpu()
                print(f"[M3DBG2] dlayer {self._dbg_tag} MLPIN std={_mi.std().item():.4g} absmax={_mi.abs().max().item():.4g} x0={_mi[0, :4].tolist()}", flush=True)
            except Exception:
                pass
        hidden_states = self.mlp(hidden_states)
        if _dbg1 and _n == 0:
            try:
                _m = hidden_states.to_torch().detach().float().cpu()
                print(f"[M3DBG2] dlayer {self._dbg_tag} mlp absmax={_m.abs().max().item():.4g} std={_m.std().item():.4g} x0={_m[0, :4].tolist()}", flush=True)
            except Exception:
                pass
        return hidden_states, residual


class MiniCPM5MoEModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix=""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.prefix = maybe_prefix(prefix, "model")
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, quant_config=quant_config,
            prefix=f"{self.prefix}.embed_tokens")
        self.layers = nn.ModuleList([
            MiniCPM5MoEDecoderLayer(config, vllm_config,
                                    prefix=f"{self.prefix}.layers.{i}")
            for i in range(int(config.num_hidden_layers))
        ])
        self.norm = RMSNorm(int(config.hidden_size), eps=config.rms_norm_eps)

    def embed_input_ids(self, input_ids):
        return self.embed_tokens(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None,
                inputs_embeds=None):
        if input_ids is not None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds
        residual = None
        import os as _os
        _dbg = _os.environ.get("M3DBG2") == "1"
        if _dbg:
            try:
                _t = hidden_states.to_torch().detach().float()
                print(f"[M3DBG2] emb shape={tuple(_t.shape)} mean={_t.mean().item():.4f} std={_t.std().item():.4f}", flush=True)
                if input_ids is not None:
                    try:
                        _ids = input_ids.to_torch().detach().tolist()
                    except Exception:
                        _ids = list(input_ids)
                    print(f"[M3DBG2] ids[:24]={_ids[:24]}", flush=True)
                try:
                    _p = positions if isinstance(positions, _torch.Tensor) \
                        else positions.to_torch()
                    _pl = _p.detach().reshape(-1).tolist()
                    print(f"[M3DBG2] pos[:12]={_pl[:12]}", flush=True)
                except Exception as _e:
                    print(f"[M3DBG2] pos dump failed: {_e}", flush=True)
            except Exception as _e:
                print(f"[M3DBG2] emb dump failed: {_e}", flush=True)
        for _li, layer in enumerate(self.layers):
            hidden_states, residual = layer(positions, hidden_states, residual)
            if _dbg:
                try:
                    # P15c: D2H-synced read — the FULL residual stream after
                    # this layer (branch + residual), the same quantity the
                    # HF oracle records per layer.
                    _b = hidden_states.to_torch().detach().float().cpu()
                    _r = residual.to_torch().detach().float().cpu()
                    _f = _b + _r
                    print(f"[M3DBG2] FULL{_li} std={_f.std().item():.4g} absmax={_f.abs().max().item():.4g} x0={[round(v, 4) for v in _f[0, :4].tolist()]}", flush=True)
                except Exception:
                    pass
        hidden_states = from_torch(residual.to_torch() + hidden_states.to_torch())
        hidden_states = self.norm(hidden_states)
        return hidden_states

    def make_empty_intermediate_tensors(self, batch_size, dtype, device):
        return IntermediateTensors()


class MiniCPM5MoEForCausalLM(
    LocalArgmaxMixin, nn.Module, SupportsLoRA, SupportsPP
):
    hf_to_vllm_mapper = {}
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings",
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix=""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.vllm_config = vllm_config
        self.quant_config = quant_config
        self.model = MiniCPM5MoEModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                int(config.vocab_size), int(config.hidden_size),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"))
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(int(config.vocab_size))
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors)

    def embed_input_ids(self, input_ids):
        return self.model.embed_input_ids(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None,
                inputs_embeds=None):
        return self.model(input_ids, positions, intermediate_tensors,
                          inputs_embeds)

    def compute_logits(self, hidden_states):
        import os as _os
        if _os.environ.get("M3DBG2") == "1":
            try:
                _n = getattr(self, "_dbg_calls", 0)
                self._dbg_calls = _n + 1
                if _n < 3:
                    _t = hidden_states.to_torch().detach().float().cpu()
                    _lg = self.logits_processor(self.lm_head, hidden_states)
                    try:
                        _lg = _lg.to_torch().detach().float().cpu()
                    except Exception:
                        pass
                    _lgr = _lg.reshape(-1) if _lg.dim() == 1 else _lg[-1]
                    _top = _lgr.topk(5)
                    _tv = [round(v, 2) for v in _top.values.tolist()]
                    print(f"[M3DBG2] logits#{_n} hs_mean={_t.mean().item():.4f} hs_std={_t.std().item():.4f} top_ids={_top.indices.tolist()} top_vals={_tv}", flush=True)
                    return _lg
            except Exception as _e:
                print(f"[M3DBG2] logits dump failed: {_e}", flush=True)
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable):
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)
