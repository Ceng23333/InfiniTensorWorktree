"""vLLM engine-component compatibility layer for the shim — v3 edition.

Re-base of vendored_vllm/vllm_compat.py (v0, torch-shaped v0 facade) on the
shim-v3 facade (handle-first). The M8 model math runs on the BRIDGE tier
(real mars torch, HF's own kernels — the S1 shim_engine / M5a numerics
lineage): projections, scores, rope, norms and embedding are torch ops over
zero-copy views; the IL-owned paged pool stays on the infinicore tier (the
M8 objective) and is served through zero-copy torch views over ic storage
(probe-A mechanism, bitwise-verified in tests/m8_probe_layer.py).

Rationale (F-M8-P1 findings, notes/M8-probe.md): the ic GEMM path with
foreign buffers is unreliable on this build (nondeterministic partial
writes — F-M8-P1-4); the bridge tier is deterministic and HF-exact, which
also makes G-M8-2 parity structural. The paged-KV ownership, block tables
and serving semantics — the actual M8 deliverable — remain IL/infinicore.

Two attention cores (ONE shared score math — paged==static is structural):
  StaticAttention — v0 semantics: contiguous bf16 buffers, append at a cursor.
  PagedAttention  — M8: K/V appended into the IL engine's PagedKVCacheConfig
                    pool through the zero-copy torch view; history gathered
                    per the host block table (eager, L4b rule).
"""
import logging
import os as _os
import re
from enum import Enum

import torch as _torch  # the bridge tier — model math (HF kernels)
import torch.nn.functional as _F

import infinitorch as it  # shim-v3 facade — structure + pool views
from infinitorch import from_torch
from infinitorch.nn import functional as _icF  # ic GEMM (P2)
nn = it.nn

logger = logging.getLogger("vllm_compat_v3")

_DEV = _torch.device("cuda") if _torch.cuda.is_available() else _torch.device("cpu")


# ---------------------------------------------------------------- config stubs
class CacheConfig:
    """vLLM-shaped cache config stub. Carries the M8PagedKV service when paged."""

    def __init__(self, paged_service=None, max_len=1024):
        self.paged_service = paged_service
        self.max_len = max_len


class QuantizationConfig:
    pass


class VllmConfig:
    class _ModelConfig:
        def __init__(self, hf_config):
            self.hf_config = hf_config

    def __init__(self, hf_config, max_len=1024, quant_config=None,
                 cache_config=None):
        self.model_config = self._ModelConfig(hf_config)
        self.quant_config = quant_config
        self.max_len = max_len
        self.cache_config = cache_config


class AttentionType(Enum):
    DECODER = "DECODER"
    ENCODER_ONLY = "ENCODER_ONLY"


class IntermediateTensors:
    def __init__(self, *a, **k):
        self._d = {}

    def __getitem__(self, k):
        return self._d[k]

    def __setitem__(self, k, v):
        self._d[k] = v

    def update(self, d):
        self._d.update(d)


def init_logger(name):
    return logging.getLogger(name)


def set_default_rope_theta(config, default_theta=1000000):
    if not getattr(config, "rope_parameters", None):
        config.rope_parameters = {"rope_theta": default_theta}
    return config


def maybe_prefix(prefix, name):
    return f"{prefix}.{name}" if prefix else name


def extract_layer_index(prefix):
    m = re.search(r"layers\.(\d+)", prefix or "")
    return int(m.group(1)) if m else 0


class PPMissingLayer:
    def __call__(self, *a, **k):
        raise RuntimeError("PPMissingLayer called (PP not supported in compat mode)")


# ------------------------------------------------- distributed stubs (TP1/PP*)
class _GroupStub:
    is_first_rank = True
    is_last_rank = True

    def rank(self):
        return 0


_PP = _GroupStub()
M9_PARALLEL = None  # set via m9_parallel.install_into_compat (TP>1)


def get_pp_group():
    if M9_PARALLEL is not None:
        return _PP  # install_into_compat replaces this module global
    return _PP


def get_tensor_model_parallel_world_size():
    if M9_PARALLEL is not None:
        return M9_PARALLEL.tp_size
    return 1


# ------------------------------------------------------- mixins (no-op stubs)
class LocalArgmaxMixin:
    pass


class SupportsLoRA:
    pass


class SupportsPP:
    pass


class SupportsEagle:
    pass


class SupportsEagle3:
    pass


class AutoWeightsLoader:
    def __init__(self, module):
        self.module = module

    def load_weights(self, weights):
        raise RuntimeError("v3 path loads via m8_vllm_paged.load_model_weights")


# ---------------------------------------------------------------- core layers
class Linear(nn.Module):
    """HF-named Linear (out, in) weight — the torch GEMM consumes x @ W.T
    (HF's own kernels; deterministic, F-M8-P1-4 workaround)."""

    def __init__(self, in_features, out_features, bias=False):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight = _torch.empty(out_features, in_features,
                                   dtype=_torch.bfloat16, device=_DEV)
        _torch.nn.init.zeros_(self.weight)
        if bias:
            self.bias = _torch.zeros(out_features, dtype=_torch.bfloat16,
                                     device=_DEV)

    def forward(self, x):
        xt = x if isinstance(x, _torch.Tensor) else x.to_torch()
        if _os.environ.get("M9_IC_GEMM") == "1":
            # P2 ic GEMM path (F-M9-1: F-M8-P1-4 does not reproduce after the
            # F-M8-P1-3/P1-6 fixes; evidence artifacts/m9/m9_iclinear_matrix*.json).
            # weight (out,in) -> (in,out) contiguous once per load; cache keyed
            # on tensor _version so load_state_dict copy_ refreshes it.
            ver = int(self.weight._version)
            if getattr(self, "_wt_ver", -1) != ver:
                self._wt_ic = self.weight.t().contiguous()
                self._wt_ver = ver
            res = _icF.linear(xt, self._wt_ic,
                              self._parameters.get("bias") if "bias" in self._parameters else None,
                              weight_is_wT=True)
            # F-M8-P1-8 barrier: ic stream sync FIRST — torch.cuda.synchronize
            # does not cover ic/hcblas streams (gm83 p0 fork race under P=4
            # interleaving); context.sync_stream is the qwen3.py precedent.
            from infinicore import context as _ictx
            _ictx.sync_stream()
            _torch.cuda.synchronize()
            return res
        out = xt @ self.weight.t()
        if "bias" in self._parameters:
            out = out + self._parameters["bias"]
        # F-M8-P1-8: the mars GEMM enqueues on hcblas streams that the torch
        # default-stream sync does NOT cover — without this barrier, later
        # reads of `out` race with the write (row-1+ garbage). Correctness
        # first; batching/refresh optimization is deferred to the perf gate.
        _torch.cuda.synchronize()
        return from_torch(out)


class RMSNorm(nn.Module):
    """HF Qwen3RMSNorm math on the bridge (fp32 variance, weight cast back);
    with the vLLM fused (x, residual) call."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = _torch.ones(dim, dtype=_torch.bfloat16, device=_DEV)
        self.eps = eps

    def forward(self, x, residual=None):
        xt = x if isinstance(x, _torch.Tensor) else x.to_torch()
        if residual is not None:
            xt = xt + residual.to_torch()
            residual_out = from_torch(xt)
        else:
            residual_out = None
        # fp32 variance chain — bitwise-matches HF's upcast RMSNorm here
        xf = xt.float()
        normed = self.weight * (xf * _torch.rsqrt(
            xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(xt.dtype)
        out = from_torch(normed)
        return (out, residual_out) if residual is not None else out


class QKVParallelLinear(nn.Module):
    """TP1 impl holding HF-named q/k/v projections; forward returns
    (fused_qkv, None), the vLLM [q | k | v] last-dim layout."""

    def __init__(self, hidden_size, head_dim, total_heads, total_kv_heads,
                 bias=False, quant_config=None, prefix=""):
        super().__init__()
        q = total_heads * head_dim
        kv = total_kv_heads * head_dim
        self.q_proj = Linear(hidden_size, q, bias=bias)
        self.k_proj = Linear(hidden_size, kv, bias=bias)
        self.v_proj = Linear(hidden_size, kv, bias=bias)

    def forward(self, x):
        qt = self.q_proj(x).to_torch()
        kt = self.k_proj(x).to_torch()
        vt = self.v_proj(x).to_torch()
        return from_torch(_torch.cat((qt, kt, vt), dim=-1)), None


class RowParallelLinear(Linear):
    def __init__(self, in_features, out_features, bias=False, quant_config=None,
                 prefix=""):
        super().__init__(in_features, out_features, bias=bias)

    def forward(self, x):
        return Linear.forward(self, x), None


class Qwen2MLP(nn.Module):
    """HF-named gate/up/down with F.silu (HF's own activation kernel)."""

    def __init__(self, hidden_size, intermediate_size, hidden_act="silu",
                 quant_config=None, prefix=""):
        super().__init__()
        self.gate_proj = Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = Linear(intermediate_size, hidden_size, bias=False)
        self.act = _F.silu

    def forward(self, x):
        gate = self.gate_proj(x).to_torch()
        up = self.up_proj(x).to_torch()
        h = self.act(gate) * up
        return self.down_proj(from_torch(h))


class ParallelLMHead(nn.Module):
    """lm_head with the HF (vocab, hidden) layout; the logits GEMM uses x @ W.T
    directly (tying shares the embedding storage — bitwise)."""

    def __init__(self, vocab_size, hidden_size, quant_config=None, prefix=""):
        super().__init__()
        self.weight = _torch.empty(vocab_size, hidden_size,
                                   dtype=_torch.bfloat16, device=_DEV)

    def tie_weights(self, embed):
        self.weight = embed.weight          # share storage (true tying)
        return self


class LogitsProcessor:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size

    def __call__(self, lm_head, hidden):
        h = hidden if isinstance(hidden, _torch.Tensor) else hidden.to_torch()
        return from_torch(h @ lm_head.weight.t())


class VocabParallelEmbedding(nn.Module):
    def __init__(self, vocab_size, hidden_size, quant_config=None, prefix=""):
        super().__init__()
        self.weight = _torch.empty(vocab_size, hidden_size,
                                   dtype=_torch.bfloat16, device=_DEV)

    def forward(self, ids):
        i = ids if isinstance(ids, _torch.Tensor) else ids.to_torch()
        return from_torch(_F.embedding(i, self.weight))


# ---------------------------------------------------------------------- rope
def get_rope(head_dim, max_position, rope_parameters,
             dual_chunk_attention_config=None):
    """HF-exact Qwen3RotaryEmbedding (inv_freq cache; fp32 freqs; cos/sin cast
    to x dtype; rotate-half). forward(positions, q, k) with q/k FLAT [T, H*D]
    — the vendored qwen3.py convention."""
    theta = 1000000.0
    rp = rope_parameters or {}
    theta = float(rp.get("rope_theta",
                         rp.get("rope_scaling", {}).get("rope_theta", theta))
                  if isinstance(rp, dict) else theta)
    attention_scaling = 1.0
    inv_freq = 1.0 / (theta ** (_torch.arange(0, head_dim, 2, dtype=_torch.int64)
                                .to(_torch.float32).to(_DEV) / head_dim))

    class _Rotary(nn.Module):
        def __init__(self):
            super().__init__()
            self.inv_freq = inv_freq
            self.max_position = max_position

        def forward(self, positions, q, k):
            pos = positions if isinstance(positions, _torch.Tensor) \
                else positions.to_torch()
            pos = pos.to(_torch.long).reshape(-1)
            freqs = pos[:, None].to(_torch.float32) * self.inv_freq[None, :]
            emb = _torch.cat((freqs, freqs), dim=-1)
            cos = (emb.cos() * attention_scaling)[:, None, :]    # [T, 1, D]
            sin = (emb.sin() * attention_scaling)[:, None, :]

            def apply(x):
                xt = x if isinstance(x, _torch.Tensor) else x.to_torch()
                T, flat = xt.shape[0], xt.shape[-1]
                H = flat // head_dim
                xh = xt.view(T, H, head_dim)
                x1, x2 = xh[..., :head_dim // 2], xh[..., head_dim // 2:]
                rot = _torch.cat((-x2, x1), dim=-1)              # HF rotate_half
                o = xh * cos.to(xt.dtype) + rot * sin.to(xt.dtype)
                return o.reshape(xt.shape).clone()   # materialize (F-M8-P1-3)

            return apply(q), apply(k)

    return _Rotary()


# ----------------------------------------------------------------- attention
def _scores_out(q4, k_hist, v_hist, q_len, t0, num_heads, num_kv_heads,
                head_dim, scaling):
    """Shared score math for both cores — HF eager_attention_forward, EXACT
    layout and op order: q/k/v in [B, H, T, D] views (built like HF's
    .transpose(1, 2) so the GEMM sees identical strides), repeat_kv via
    expand+reshape, bf16 q@k^T * scaling, additive bottom-right causal mask,
    fp32 softmax cast back, bf16 @v. q4 [T,H,D]; histories [t_tot,KVH,D]."""
    B = 1
    query_states = q4.view(B, q_len, num_heads, head_dim).transpose(1, 2)
    key_states = k_hist[: t0 + q_len].view(B, t0 + q_len, num_kv_heads,
                                           head_dim).transpose(1, 2)
    value_states = v_hist[: t0 + q_len].view(B, t0 + q_len, num_kv_heads,
                                             head_dim).transpose(1, 2)
    n_rep = num_heads // num_kv_heads
    if n_rep > 1:
        # HF repeat_kv: expand + reshape (materializes [B, KVH*n_rep, T, D])
        b, kvh, tt, d = key_states.shape
        key_states = key_states[:, :, None, :, :].expand(
            b, kvh, n_rep, tt, d).reshape(b, kvh * n_rep, tt, d)
        value_states = value_states[:, :, None, :, :].expand(
            b, kvh, n_rep, tt, d).reshape(b, kvh * n_rep, tt, d)
    t_tot = t0 + q_len
    min_val = _torch.finfo(query_states.dtype).min
    base = _torch.full((q_len, t_tot), min_val, device=query_states.device,
                       dtype=query_states.dtype)
    keep = _torch.arange(t_tot, device=query_states.device).view(1, -1) <= \
        _torch.arange(t_tot - q_len, t_tot, device=query_states.device).view(-1, 1)
    causal_mask = base.masked_fill(keep, 0.0).unsqueeze(0).unsqueeze(0)
    attn_weights = _torch.matmul(query_states, key_states.transpose(2, 3)) \
        * scaling
    attn_weights = attn_weights + causal_mask
    attn_weights = _F.softmax(attn_weights, dim=-1, dtype=_torch.float32) \
        .to(query_states.dtype)
    attn_output = _torch.matmul(attn_weights, value_states)      # [B,H,T,D]
    return attn_output.transpose(1, 2).reshape(q_len, num_heads * head_dim)


class StaticAttention(nn.Module):
    """v0 Attention semantics: contiguous bf16 buffers, append at a cursor."""

    def __init__(self, num_heads, head_dim, scaling, num_kv_heads=None,
                 cache_config=None, quant_config=None, max_len=1024,
                 per_layer_sliding_window=None, prefix="", attn_type=None, **k):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scaling = scaling
        self.num_kv_heads = num_kv_heads or num_heads
        self.max_len = cache_config.max_len if cache_config else max_len
        self.k_cache = None
        self.v_cache = None
        self.t = 0

    def _ensure_cache(self, dev):
        if self.k_cache is None:
            self.k_cache = _torch.zeros(self.max_len, self.num_kv_heads,
                                        self.head_dim, dtype=_torch.bfloat16,
                                        device=dev)
            self.v_cache = _torch.zeros(self.max_len, self.num_kv_heads,
                                        self.head_dim, dtype=_torch.bfloat16,
                                        device=dev)

    def reset(self):
        self.t = 0

    def forward(self, q, k, v):
        _tt = lambda t: t if isinstance(t, _torch.Tensor) else t.to_torch()
        qt = _tt(q)
        T = qt.shape[0]
        k4 = _tt(k).view(T, self.num_kv_heads, self.head_dim)
        v4 = _tt(v).view(T, self.num_kv_heads, self.head_dim)
        self._ensure_cache(qt.device)
        if _os.environ.get("M8_CAPTURE"):
            self._last_k4 = k4.clone()
            self._last_q4 = qt.view(T, self.num_heads, self.head_dim).clone()
            self._last_v4 = v4.clone()
            self._last_out = None
        t0 = self.t
        self.k_cache[t0:t0 + T] = k4
        self.v_cache[t0:t0 + T] = v4
        self.t += T
        out = _scores_out(qt.view(T, self.num_heads, self.head_dim),
                          self.k_cache, self.v_cache, T, t0,
                          self.num_heads, self.num_kv_heads, self.head_dim,
                          self.scaling)
        if _os.environ.get("M8_CAPTURE"):
            self._last_out = out.clone()
        return from_torch(out.contiguous())


class PagedAttention(nn.Module):
    """M8 core: K/V into the IL paged pool, history per host block table.

    forward(q, k, v) reads the step context from the paged service:
      {"slots": [(block, offset) x T], "table": [block ids], "t0": past_len}
    Slot writes and the gather go through the zero-copy torch view over the
    ic pool (probe-A mechanism); eager host-side only (L4b rule)."""

    def __init__(self, num_heads, head_dim, scaling, num_kv_heads=None,
                 cache_config=None, quant_config=None, max_len=1024,
                 per_layer_sliding_window=None, prefix="", attn_type=None, **k):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scaling = scaling
        self.num_kv_heads = num_kv_heads or num_heads
        self.service = cache_config.paged_service if cache_config else None
        self.layer_idx = extract_layer_index(prefix)

    def forward(self, q, k, v):
        svc = self.service
        ctx = svc.step_ctx                                       # set per step
        _tt = lambda t: t if isinstance(t, _torch.Tensor) else t.to_torch()
        qt = _tt(q)
        T = qt.shape[0]
        k4 = _tt(k).view(T, self.num_kv_heads, self.head_dim)
        v4 = _tt(v).view(T, self.num_kv_heads, self.head_dim)
        if _os.environ.get("M8_CAPTURE"):
            self._last_k4 = k4.clone()
            self._last_q4 = qt.view(T, self.num_heads, self.head_dim).clone()
            self._last_v4 = v4.clone()
        pool_k, pool_v = svc.layer_views(self.layer_idx)          # [NB, BS, KVH, D]
        for j, (b, o) in enumerate(ctx["slots"]):
            pool_k[b, o] = k4[j]
            pool_v[b, o] = v4[j]
        if _os.environ.get("M8_CAPTURE"):
            _torch.cuda.synchronize()
            self._last_pool0 = pool_k[ctx["table"]].reshape(
                -1, pool_k.shape[-2], pool_k.shape[-1])[:len(ctx["slots"])].clone()
        table = ctx["table"]
        used_k = pool_k[table]                                    # [nb, BS, KVH, D]
        used_v = pool_v[table]
        kh = used_k.reshape(-1, self.num_kv_heads, self.head_dim)
        vh = used_v.reshape(-1, self.num_kv_heads, self.head_dim)
        out = _scores_out(qt.view(T, self.num_heads, self.head_dim),
                          kh, vh, T, ctx["t0"],
                          self.num_heads, self.num_kv_heads, self.head_dim,
                          self.scaling)
        if _os.environ.get("M8_CAPTURE"):
            self._last_out = out.clone()
        return from_torch(out.contiguous())


EncoderOnlyAttention = StaticAttention


def Attention(num_heads, head_dim, scaling, num_kv_heads=None, cache_config=None,
              **kw):
    """Core selector: PagedAttention when the cache config carries the M8
    paged service, else the v0-semantics StaticAttention."""
    cls = PagedAttention if (cache_config is not None and
                             cache_config.paged_service is not None) \
        else StaticAttention
    return cls(num_heads, head_dim, scaling, num_kv_heads=num_kv_heads,
               cache_config=cache_config, **kw)


# ---------------------------------------------- shim-side module builder hook
def set_shim_torch(shim):
    global it
    it = shim
