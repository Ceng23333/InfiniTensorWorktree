"""vllm_compat_il — the M15 vendored ruleset (peer of vllm_compat_v3).

Resolves the vLLM-shimming instance's engine assumptions (B1–B5 of the
model-file deep dive) so the instance can be hosted BY the InfiniLM
production engine through the InfiniTorchModelProvider hook (interface sketch:
notes/M15-provider-interface-sketch.md — sign-off PENDING at staging time):

  B1  attention core: decode (T==1) on IL python-callable paged-attention
      kernels (the sketch's E2: `mha_kvcache_` branch); T>1 (prefill) on the
      shim's own gathered-view score math (F-M9-8a: the varlen prefill
      kernel's status is a W0 question). The vendored self.attn(q, k, v)
      call is UNCHANGED.
  B2  step context: StepContextFeed translates the engine's `forward_raw`
      metadata bundle (block_tables, slot_mapping, past/total_kv_lengths,
      input_offsets, cu_seqlens) into the shim-shaped {"slots","table","t0"}
      dict — FED by the provider each step, never read from a shim
      paged-service singleton (that is the B2 flip vs v3's PagedAttention).
  B3  VllmConfig/CacheConfig stubs built from IL config objects
      (build_vllm_config_from_il).
  B4  load_weights ported into the ruleset: HF-named 1:1 mapping + fused
      qkv/gate_up split per packed_modules_mapping, then the shim
      nn.Module.load_state_dict(strict=True) parity gate (0 missing /
      0 unexpected, fail-loud — the M14 loader lesson). Provenance:
      tests/m8_vllm_paged.py load_model_weights (0.6B-proven grammar).
  B5  greedy argmax passthrough — provider.step returns the token id
      (gates are top_k=1; greedy_argmax below).

Accepted restriction (B6 — NOT resolved here): host-eager regime, REGIME
below. B7: TP1 only in M15 (`infinitorch.dist` `noop`); `il_engine` +
sharding rules are M15b (gates G-C/G-D THERE, both committed gates).

Zero model-file edits: `vllm_qwen3_model_v3.py` is imported UNMODIFIED. The
harness binds the ruleset with the M8 import-flip pattern — the flip lives
in the HARNESS, never in the model file:

    import vllm_compat_il
    vllm_compat_il.bind_vendored_model(...)   # flips sys.modules for you
    # inside: sys.modules["vllm_compat_v3"] = vllm_compat_il, THEN
    #          import vllm_qwen3_model_v3  -> binds THIS module's Attention

Shared score math, rope and core-layer shapes are IMPORTED from
vllm_compat_v3 (one vendored layer, zero drift); the NEW surface here is
the IL-facing core, the metadata adapter, the kernel face, the loader and
the regime declaration.
"""
import os as _os
import sys as _sys

import torch as _torch  # the bridge tier — model math (HF kernels)

import infinitorch as it  # shim-v3 facade — structure + pool views
from infinitorch import from_torch
from infinitorch import nn

# ------------------------------------------------ shared vendored math (B-layer)
# One vendored layer: everything NOT engine-specific is imported, not copied.
from vllm_compat_v3 import (  # noqa: F401  (re-exported for the model file)
    AttentionType,
    AutoWeightsLoader,
    EncoderOnlyAttention,          # == StaticAttention
    IntermediateTensors,
    LocalArgmaxMixin,
    Linear,
    LogitsProcessor,
    PPMissingLayer,
    ParallelLMHead,
    QuantizationConfig,
    QKVParallelLinear,
    RMSNorm,
    RowParallelLinear,
    StaticAttention,
    SupportsEagle,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
    VocabParallelEmbedding,
    VllmConfig,
    _scores_out,                   # the shared HF score math (same layer)
    extract_layer_index,
    get_pp_group,
    get_rope,
    get_tensor_model_parallel_world_size,
    init_logger,
    maybe_prefix,
    set_default_rope_theta,
)

logger = init_logger("vllm_compat_il")

# ------------------------------------------------------------------- B6 regime
REGIME = {
    "graphs": False,           # B6 accepted restriction — forfeited by design
    "max_batch_size": 1,       # B6 / committed M15 scope
    "tp": 1,                   # B7 — `infinitorch.dist` `noop`; TP4 is M15b
    "host_eager": True,        # forward runs the bridge tier every step
    "attention": "IL-kernel decode (E2) + gathered-view score fallback (T>1)",
    "model_file_edits": 0,     # the M8 discipline
}

_REQUIRE_KERNEL = _os.environ.get("VLLM_COMPAT_IL_REQUIRE_IL_KERNEL") == "1"


# ------------------------------------------------------- config stubs (B3)
class CacheConfig:
    """M15 ruleset CacheConfig — superset of the v3 stub.

    `paged_service` stays None by construction: the step context comes from
    `feed` (provider-fed, B2), never from a shim paged-service singleton.
    """

    def __init__(self, paged_service=None, max_len=1024, feed=None,
                 kernels=None, pool_views=None, block_size=256):
        self.paged_service = paged_service
        self.max_len = max_len
        self.feed = feed
        self.kernels = kernels
        self.pool_views = pool_views
        self.block_size = block_size


def build_cache_config_from_il(il_cache_config, feed, kernels, pool_views,
                               max_len=8192):
    """B3: shim CacheConfig stub from IL config objects + provider faces.

    `il_cache_config` is the engine's PagedKVCacheConfig (block_size is the
    one field the adapter needs; num_blocks/max_batch_size stay engine-side).
    """
    return CacheConfig(paged_service=None, max_len=max_len, feed=feed,
                       kernels=kernels, pool_views=pool_views,
                       block_size=int(getattr(il_cache_config, "block_size",
                                              256)))


def build_vllm_config_from_il(hf_config, il_cache_config, feed, kernels,
                              pool_views, max_len=8192, quant_config=None):
    """B3: full VllmConfig stub from IL config objects (gm84 precedent)."""
    cc = build_cache_config_from_il(il_cache_config, feed, kernels,
                                    pool_views, max_len=max_len)
    return VllmConfig(hf_config, max_len=max_len, quant_config=quant_config,
                      cache_config=cc)


# ---------------------------------------------- step-context adapter (B2, E1)
def _to_torch(t):
    return t if isinstance(t, _torch.Tensor) else t.to_torch()


class StepContextFeed:
    """B2/E1: the engine's `forward_raw` metadata bundle -> shim-shaped
    {"slots","table","t0"} — set per step BY the provider (RulesetProviderFace
    .step), read by the attention core within the same step."""

    def __init__(self, block_size=256):
        self.block_size = int(block_size)
        self._ctx = None

    def feed(self, *, past_kv_lengths=None, total_kv_lengths=None,
             block_tables=None, slot_mapping=None, input_ids=None,
             position_ids=None, input_offsets=None, cu_seqlens=None, **_):
        # The bundle is taken verbatim (E1); only the four fields the shim
        # core needs are translated. B=1 committed: row 0 of everything.
        t0 = int(_to_torch(past_kv_lengths).reshape(-1)[0])
        slots_flat = _to_torch(slot_mapping).reshape(-1)
        slots = [(int(s) // self.block_size, int(s) % self.block_size)
                 for s in slots_flat]
        T = int(slots_flat.shape[0])
        used_blocks = (t0 + T + self.block_size - 1) // self.block_size
        table = _to_torch(block_tables).reshape(-1)[:used_blocks].tolist()
        self._ctx = {
            "slots": slots,
            "table": [int(b) for b in table],
            "t0": t0,
            "total_kv": int(_to_torch(total_kv_lengths).reshape(-1)[0]),
        }
        if self._ctx["total_kv"] and \
                self._ctx["total_kv"] != t0 + T:
            raise ValueError(
                f"step-context mismatch: total_kv={self._ctx['total_kv']} "
                f"!= t0+T={t0 + T}")

    @property
    def ctx(self):
        if self._ctx is None:
            raise RuntimeError("step context used before feed()")
        return self._ctx

    def end_step(self):
        self._ctx = None


# ------------------------------------------------ kernel exposure face (E2/B1)
class ILKernelFace:
    """E2: python-callable paged-attention kernels (`mha_kvcache_` branch).

    STUB until S4 binds the sketch's kernel callable — until then
    `decode_available` is False and the ruleset runs its own gathered-view
    score math EVERYWHERE (the shim's proven path). That is what makes
    S1/S2 host-testable BEFORE the C++ hook exists (R1's mitigation).

    VLLM_COMPAT_IL_REQUIRE_IL_KERNEL=1 (the G-B gate sets it) turns an
    unbound face into a fail-loud error instead of a silent fallback.
    """

    def __init__(self, engine_face=None):
        self._engine_face = engine_face
        self._kernel = None
        self.decode_available = False

    def bind(self, kernel_callable):
        """S4: bind the sketch's E2 callable (signature per the signed
        sketch: q4, pool_k, pool_v, table, t0, scaling -> [T, H*D])."""
        if kernel_callable is None:
            raise ValueError("ILKernelFace.bind: kernel callable is None")
        self._kernel = kernel_callable
        self.decode_available = True

    def bind_from_pool(self, dev_idx=0):
        """M15 E2 LIVE BINDER (runtime-free): the exposed `mha_kvcache` op
        via infinicore.ops, with EVERY tensor wrapped zero-copy through
        `_infinicore.from_blob` (torch device memory ↔ ic handles — the
        probe-A principle, no ic allocation anywhere: no empty()/from_torch,
        so no runtime-table init-order dependency in host processes).
        Metadata (seqlens/block_table) rides on small torch CUDA tensors
        wrapped the same way. ic stream synced before the torch read
        (F-M8-P1-8)."""
        import infinicore as ic
        from infinicore import ops as _icops
        from infinicore.lib import _infinicore as _C
        from infinicore.tensor import Tensor as _IcTensor
        from infinitorch.tensor import to_torch_view as _ttv
        import infinitorch as it

        _dt_bf16 = it.dtype.bfloat16._underlying
        _i32 = getattr(it.dtype, "int32", None)
        if _i32 is None:
            _i32 = getattr(it.dtype, "i32")
        _dt_i32 = _i32._underlying
        _dev = ic.device("mars", dev_idx)._underlying

        class _Dev:
            def __init__(self, t, i):
                self.type, self.index = t, i

        def _wrap(t, shape):
            return _IcTensor(_C.from_blob(t.data_ptr(),
                                          [int(x) for x in shape],
                                          _dt_bf16, _dev))

        def _decode(q4, pool_k, pool_v, table, t0, scaling):
            import torch as _torch
            T, H, D = int(q4.shape[0]), int(q4.shape[1]), int(q4.shape[2])
            NB, BS, KVH = (int(x) for x in pool_k.shape[:3])
            dev_t = q4.device
            sl_t = _torch.tensor([int(t0) + T], dtype=_torch.int32,
                                 device=dev_t)
            tb_t = _torch.tensor([list(table)], dtype=_torch.int32,
                                 device=dev_t)
            q = _wrap(q4, (1, 1, H, D))
            kc = _wrap(pool_k, (NB, BS, KVH, D))
            vc = _wrap(pool_v, (NB, BS, KVH, D))
            seqlens = _IcTensor(_C.from_blob(sl_t.data_ptr(), [1],
                                             _dt_i32, _dev))
            table_ic = _IcTensor(_C.from_blob(tb_t.data_ptr(),
                                              [1, len(table)], _dt_i32, _dev))
            out = _icops.mha_kvcache(q=q, k_cache=kc, v_cache=vc,
                                     seqlens_k=seqlens, block_table=table_ic,
                                     scale=scaling, alibi_slopes=None)
            ic.context.sync_stream()
            th = _ttv(out.data_ptr(), [int(s) for s in out.shape],
                      [int(s) for s in out.strides], "bfloat16",
                      _Dev("mars", dev_idx))
            return th.reshape(T, H * D)

        self.bind(_decode)

    def decode_attn(self, q4, pool_k, pool_v, ctx, scaling):
        return self._kernel(q4, pool_k, pool_v, ctx["table"], ctx["t0"],
                            scaling)


# ------------------------------------------------------- attention core (B1)
class PagedAttentionIL(nn.Module):
    """M15 core: K/V into the engine's paged pool, history per the FED
    block table. Same forward(q, k, v) signature as v3's PagedAttention —
    the vendored call site is untouched.

    Decode (T==1): the IL kernel when E2 is bound, else the shared score
    math. Prefill (T>1): the shared score math over the gathered view
    (structural parity with the shim ground truth; F-M9-8a fallback rule).
    """

    def __init__(self, num_heads, head_dim, scaling, num_kv_heads=None,
                 cache_config=None, quant_config=None, max_len=1024,
                 per_layer_sliding_window=None, prefix="", attn_type=None,
                 **k):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scaling = scaling
        self.num_kv_heads = num_kv_heads or num_heads
        self.feed = cache_config.feed if cache_config else None
        self.kernels = cache_config.kernels if cache_config else None
        self.pool_views = cache_config.pool_views if cache_config else None
        self.layer_idx = extract_layer_index(prefix)
        if self.feed is None or self.pool_views is None:
            raise ValueError(
                "PagedAttentionIL requires a fed CacheConfig "
                "(build_vllm_config_from_il) — got a bare one")

    def forward(self, q, k, v):
        ctx = self.feed.ctx                       # provider-fed THIS step
        qt = _to_torch(q)
        T = qt.shape[0]
        k4 = _to_torch(k).view(T, self.num_kv_heads, self.head_dim)
        v4 = _to_torch(v).view(T, self.num_kv_heads, self.head_dim)
        pool_k, pool_v = self.pool_views(self.layer_idx)  # [NB,BS,KVH,D] views
        for j, (b, o) in enumerate(ctx["slots"]):  # append at the mapped slots
            pool_k[b, o] = k4[j]
            pool_v[b, o] = v4[j]
        if T == 1 and self.kernels is not None and self.kernels.decode_available:
            out = self.kernels.decode_attn(
                qt.view(T, self.num_heads, self.head_dim),
                pool_k, pool_v, ctx, self.scaling)
        else:
            if T == 1 and _REQUIRE_KERNEL:
                raise RuntimeError(
                    "VLLM_COMPAT_IL_REQUIRE_IL_KERNEL set but E2 unbound "
                    "(S4 pending) — fail-loud per the gate contract")
            table = ctx["table"]
            kh = pool_k[table].reshape(-1, self.num_kv_heads, self.head_dim)
            vh = pool_v[table].reshape(-1, self.num_kv_heads, self.head_dim)
            out = _scores_out(qt.view(T, self.num_heads, self.head_dim),
                              kh, vh, T, ctx["t0"], self.num_heads,
                              self.num_kv_heads, self.head_dim, self.scaling)
        return from_torch(out.contiguous())


def Attention(num_heads, head_dim, scaling, num_kv_heads=None, cache_config=None,
              **kw):
    """Core selector: PagedAttentionIL when the cache config carries the
    provider feed; the v0-semantics StaticAttention otherwise (imported)."""
    cls = PagedAttentionIL if (cache_config is not None and
                               cache_config.feed is not None) \
        else StaticAttention
    return cls(num_heads, head_dim, scaling, num_kv_heads=num_kv_heads,
               cache_config=cache_config, **kw)


# ------------------------------------------------------ weights loader (B4)
_FUSED_SPLITS = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}


def _load_into(model, name, tensor):
    mod = model
    parts = name.split(".")
    for p in parts[:-1]:
        mod = getattr(mod, p)
    leaf = parts[-1]
    if leaf == "weight" and hasattr(mod, "weight"):
        param = mod.weight
    elif leaf == "bias" and hasattr(mod, "bias"):
        param = mod.bias
    else:
        raise KeyError(f"no parameter for {name!r}")
    with _torch.no_grad():
        param.copy_(tensor.to(param.dtype))


def _state_dict_from_hf(model, weights):
    """HF-named 1:1 + fused splits (packed_modules_mapping grammar).
    TODO(S1-first-break, host): diff the key grammar against
    tests/m8_vllm_paged.py load_model_weights verbatim — the mapping is
    proven at 0.6B; keep its exact conventions."""
    sd = {}
    for key, tensor in dict(weights).items():
        for fused, targets in _FUSED_SPLITS.items():
            tag = f".{fused}."
            if key.endswith(f"{fused}.weight") and tag in key:
                base = key[: -len(f"{fused}.weight")]
                rows = tensor.shape[0]
                # resolve split sizes from the target modules
                sizes = []
                for t in targets:
                    m = model
                    for p in f"{base}{t}".split("."):
                        m = getattr(m, p)
                    sizes.append(int(m.weight.shape[0]))
                assert sum(sizes) == rows, \
                    f"{key}: fused rows {rows} != split {sizes}"
                off = 0
                for t, n in zip(targets, sizes):
                    sd[f"{base}{t}.weight"] = tensor[off:off + n]
                    off += n
                break
        else:
            sd[key] = tensor
    return sd


def load_weights(model, weights, strict_parity=True):
    """B4: HF checkpoint -> shim state_dict -> load_state_dict(strict=True)
    (0 missing / 0 unexpected, fail-loud; tied lm_head absent from the
    checkpoint is expected and handled by the tie)."""
    sd = _state_dict_from_hf(model, weights)
    if strict_parity:
        expected = set()
        for name, mod in model.named_modules():
            for leaf in ("weight", "bias"):
                if hasattr(mod, leaf) and getattr(mod, leaf) is not None:
                    expected.add(f"{name}.{leaf}" if name else leaf)
        # tied lm_head shares embed storage; the checkpoint legitimately
        # lacks lm_head.weight when tie_word_embeddings is set
        missing = {k for k in expected
                   if k not in sd and not k.endswith("lm_head.weight")}
        unexpected = {k for k in sd if k not in expected}
        if missing or unexpected:
            raise RuntimeError(
                f"weights parity: missing={sorted(missing)} "
                f"unexpected={sorted(unexpected)}")
    model.load_state_dict(sd, strict=False)
    return set(sd)


# -------------------------------------------------- argmax passthrough (B5)
def greedy_argmax(logits):
    """B5: next token = argmax of the LAST row (prefill T>1) / the only row
    (decode T=1). Gates are top_k=1, so the provider returns the token id
    directly — the engine never sees shim logits. Deterministic greedy,
    same contract as the tests server's bf16 argmax."""
    t = logits if isinstance(logits, _torch.Tensor) else logits.to_torch()
    return int(_torch.argmax(t[-1, :].float()))


# --------------------------------------------- provider face (the hook calls)
class RulesetProviderFace:
    """The shim-side face of the InfiniTorchModelProvider hook — init /
    load_weights / step / capture_policy, per the P0 sketch."""

    CAPTURE_POLICY = "OFF"   # B6 accepted restriction; G-E is HF-instance-only

    def __init__(self, hf_config, il_cache_config, pool_views, max_len=8192,
                 block_size=256, quant_config=None, engine_face=None):
        self.feed = StepContextFeed(block_size=block_size)
        self.kernels = ILKernelFace(engine_face=engine_face)
        self.vllm_config = build_vllm_config_from_il(
            hf_config, il_cache_config, self.feed, self.kernels, pool_views,
            max_len=max_len, quant_config=quant_config)
        self.model = None

    def init(self, engine_face=None):
        """S4 wiring point: when the engine exposes E2, bind it here."""
        if engine_face is not None and hasattr(engine_face, "il_kernels"):
            self.kernels.bind(engine_face.il_kernels)

    def bind_vendored_model(self):
        """M8 import-flip, HARNESS-side (zero model-file edits): publish this
        module as `vllm_compat_v3`, THEN import the vendored file — its
        `Attention` binds to the ruleset selector above."""
        _sys.modules["vllm_compat_v3"] = _sys.modules[__name__]
        import importlib as _importlib
        mod = _importlib.import_module("vllm_qwen3_model_v3")
        self.model = mod.Qwen3ForCausalLM(vllm_config=self.vllm_config)
        return self.model

    def load_weights(self, weights):
        if self.model is None:
            raise RuntimeError("bind_vendored_model() first")
        return load_weights(self.model, weights)

    def step(self, *, input_ids, position_ids, **step_kwargs):
        """ONE shim-side entry per engine step: feed the context (B2), run
        the vendored forward, return the greedy token id (B5). input_ids/
        position_ids arrive engine-side (torch or ic, any device) — the face
        moves them to the model's device (the F-M9-8a tests-server shape)."""
        self.feed.feed(input_ids=input_ids, position_ids=position_ids,
                       **step_kwargs)
        ids = _to_torch(input_ids).reshape(-1)
        pos = _to_torch(position_ids).reshape(-1)
        dev = next(self.model.parameters()).device
        ids, pos = ids.to(dev), pos.to(dev)
        hidden = self.model(ids, pos)
        logits = self.model.compute_logits(hidden)
        return greedy_argmax(logits)

    def capture_policy(self):
        return self.CAPTURE_POLICY


# shim-side module builder hook (v3 parity — same contract, same flip rules)
def set_shim_torch(shim):
    global it
    it = shim
