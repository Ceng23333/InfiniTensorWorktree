"""vLLM engine-component compatibility layer for the shim.

Provides vLLM-shaped names (VllmConfig, QKVParallelLinear, RowParallelLinear, RMSNorm,
get_rope, Attention, ParallelLMHead, LogitsProcessor, PP/distributed stubs) backed by
shim/infinilm-equivalent implementations, so a vendored copy of vLLM's qwen3.py can run
on the shim's native infinicore tier with HF-style weights.
"""
import json
import logging
import math
from enum import Enum

import infinitorch as torch  # the shim facade — all ops run on the native infinicore tier
nn = torch.nn
F = torch.nn.functional

logger = logging.getLogger("vllm_compat")


# ---------------------------------------------------------------- config stubs
class CacheConfig:
    def __init__(self, *a, **k):
        pass


class QuantizationConfig:
    pass


class VllmConfig:
    """Carries the HF config + runtime knobs where vllm_config is expected."""

    class _ModelConfig:
        def __init__(self, hf_config):
            self.hf_config = hf_config

    def __init__(self, hf_config, max_len=1024, quant_config=None):
        self.model_config = self._ModelConfig(hf_config)
        self.quant_config = quant_config
        self.max_len = max_len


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
    import re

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


def get_pp_group():
    return _PP


def get_tensor_model_parallel_world_size():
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
    """Not used by the shim runner (weights load via infinitorch.loader)."""

    def __init__(self, module):
        self.module = module

    def load_weights(self, weights):
        raise RuntimeError("use infinitorch.loader.load_safetensors for this path")


# ---------------------------------------------------------------- core layers
class RMSNorm(nn.Module):
    """vLLM-semantics RMSNorm: variance form, optional fused (x, residual) call."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x, residual=None):
        orig_dtype = x.dtype
        if residual is None:
            out = self._norm(x.to(torch.float32)).to(orig_dtype) * self.weight
            return out
        x = x + residual
        residual = x
        out = self._norm(x.to(torch.float32)).to(orig_dtype) * self.weight
        return out, residual


class QKVParallelLinear(nn.Module):
    """TP1 plain implementation holding HF-named q/k/v projections.

    forward returns (fused_qkv, None) so the vendored file's
    `qkv, _ = self.qkv_proj(hidden)` keeps working; the fused layout is
    [q | k | v] along the last dim, matching vLLM.
    """

    def __init__(self, hidden_size, head_dim, total_heads, total_kv_heads,
                 bias=False, quant_config=None, prefix=""):
        super().__init__()
        q = total_heads * head_dim
        kv = total_kv_heads * head_dim
        self.q_proj = nn.Linear(hidden_size, q, bias=bias)
        self.k_proj = nn.Linear(hidden_size, kv, bias=bias)
        self.v_proj = nn.Linear(hidden_size, kv, bias=bias)

    def forward(self, x):
        return torch.cat([self.q_proj(x), self.k_proj(x), self.v_proj(x)], dim=-1), None


class RowParallelLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=False, quant_config=None, prefix=""):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x):
        return x @ self.weight.T + (self.bias if self.bias is not None else 0), None


class Qwen2MLP(nn.Module):
    """HF-named gate/up/down with silu-mul activation (vllm Qwen2MLP semantics)."""

    def __init__(self, hidden_size, intermediate_size, hidden_act="silu",
                 quant_config=None, prefix=""):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act = torch.nn.functional.silu

    def forward(self, x):
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


class ParallelLMHead(nn.Module):
    def __init__(self, vocab_size, hidden_size, quant_config=None, prefix=""):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, hidden_size))

    def tie_weights(self, embed):
        with torch.no_grad():
            self.weight.copy_(embed.weight)
        return self


class LogitsProcessor:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size

    def __call__(self, lm_head, hidden):
        return hidden @ lm_head.weight.T


class VocabParallelEmbedding(nn.Module):
    def __init__(self, vocab_size, hidden_size, quant_config=None, prefix=""):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, hidden_size))

    def forward(self, ids):
        return torch.nn.functional.embedding(ids, self.weight)


def get_rope(head_dim, max_position, rope_parameters, dual_chunk_attention_config=None):
    """Neox-style rotary with fp32 cos/sin cache; forward(positions, q, k).

    Accepts q/k as 3-D [B,T,H*D] (flat) or 4-D [B,T,H,D]; returns same shapes.
    """
    theta = 1000000.0
    rp = rope_parameters or {}
    theta = float(rp.get("rope_theta", rp.get("rope_scaling", {}).get("rope_theta", theta))
                  if isinstance(rp, dict) else theta)
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))

    class _Rotary(nn.Module):
        def __init__(self):
            super().__init__()
            self.inv = inv
            self.max_position = max_position

        def forward(self, positions, q, k):
            pos = positions.reshape(-1).to(torch.float32)          # [T]
            f = pos[:, None] * self.inv.to(pos.device)[None, :]    # [T, hd/2]
            cos = f.cos().to(q.dtype)[None, :, None, :]            # [1, T, 1, hd/2]
            sin = f.sin().to(q.dtype)[None, :, None, :]

            def apply(x):
                orig = x.shape
                if x.dim() == 3:
                    xh = x.view(x.shape[0], x.shape[1], -1, head_dim)
                else:
                    xh = x
                x1, x2 = xh[..., :head_dim // 2], xh[..., head_dim // 2:]
                o = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
                return o.reshape(orig)

            return apply(q), apply(k)

    return _Rotary()


class Attention(nn.Module):
    """Static-KV eager attention core (shim semantics: bottom-right causal).

    Accepts q as 3-D [B,T,H*D] flat or 4-D [B,T,H,D]; k/v likewise (kv heads).
    """

    def __init__(self, num_heads, head_dim, scaling, num_kv_heads=None,
                 cache_config=None, quant_config=None, max_len=1024,
                 per_layer_sliding_window=None, prefix="", attn_type=None, **k):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scaling = scaling
        self.num_kv_heads = num_kv_heads or num_heads
        self.max_len = max_len
        self.k_cache = None
        self.v_cache = None
        self.t = 0

    def to(self, device, *a, **k):
        super().to(device, *a, **k)
        try:
            dev = next(self.parameters()).device
        except StopIteration:
            dev = device
        self.k_cache = torch.empty(self.max_len, self.num_kv_heads, self.head_dim,
                                   dtype=torch.bfloat16, device=dev)
        self.v_cache = torch.empty(self.max_len, self.num_kv_heads, self.head_dim,
                                   dtype=torch.bfloat16, device=dev)
        self.t = 0
        return self

    def reset(self):
        self.t = 0

    def forward(self, q, k, v):
        if q.dim() == 3:  # flat [B,T,H*D]
            B, T, Dtot = q.shape
            q = q.view(B, T, -1, self.head_dim)
            k = k.view(B, T, -1, self.head_dim)
            v = v.view(B, T, -1, self.head_dim)
        B, T, H, D = q.shape
        if self.k_cache is None:
            self.to(q.device)
        t0 = self.t
        self.k_cache[t0:t0 + T] = k.reshape(-1, self.num_kv_heads, D)
        self.v_cache[t0:t0 + T] = v.reshape(-1, self.num_kv_heads, D)
        self.t += T
        qf = (q * self.scaling).transpose(1, 2).to(torch.float32)            # [B,H,T,D]
        kk = self.k_cache[:self.t].transpose(0, 1).unsqueeze(0).to(torch.float32)
        vv = self.v_cache[:self.t].transpose(0, 1).unsqueeze(0).to(torch.float32)
        rep = H // self.num_kv_heads
        if rep > 1:
            kk = kk.repeat_interleave(rep, dim=1)
            vv = vv.repeat_interleave(rep, dim=1)
        scores = qf @ kk.transpose(-1, -2)                                    # [B,H,T,t]
        if T > 1:                                                             # causal (prefill)
            mask = torch.zeros(T, self.t, device=q.device)
            for i in range(T):
                mask[i, t0 + i + 1:] = float("-inf")
            scores = scores + mask
        out = torch.softmax(scores, dim=-1) @ vv                              # [B,H,T,D]
        out = out.transpose(1, 2).to(q.dtype).reshape(B, T, H * D)
        return out


EncoderOnlyAttention = Attention


# ---------------------------------------------- shim-side module builder hook
def set_shim_torch(shim):
    """Called by the vendored file wrapper after `import infinitorch as torch`."""
    global torch
    torch = shim
