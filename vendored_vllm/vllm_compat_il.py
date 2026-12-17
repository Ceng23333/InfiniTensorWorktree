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
_DEV_TYPE = _os.environ.get("INFINITORCH_DEVICE_TYPE", "mars")  # C610 port P6b: device type env-selected

import os as _os
import sys as _sys

import torch as _torch  # the bridge tier — model math (HF kernels)
import torch.nn.functional as _F

import infinitorch as it  # shim-v3 facade — structure + pool views
from infinitorch import from_torch as _from_torch_ic
from infinitorch import nn

# the bridge-tier default device — NO index: tensors land on the CALLING
# THREAD's current CUDA device (thread-local in torch), which is what makes
# the one-process rank-thread model work (each rank thread sets its card).
_DEV = _torch.device("cuda") if _torch.cuda.is_available() else _torch.device("cpu")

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
    "tp": "config",            # L-tp4: follows the engine's tensor_parallel_size
                               # (was: 1 — `infinitorch.dist` noop, B7). TP>1
                               # engages the ruleset sharding rules above.
    "host_eager": True,        # forward runs the bridge tier every step
    "attention": "IL-kernel decode (E2) + gathered-view score fallback (T>1)",
    "model_file_edits": 0,     # the M8 discipline (TP bindings are harness-side)
    "collectives": "m9ccl CCL allreduce (o_proj, down_proj; 2/layer); "
                   "embed/lm_head replicated+tied, votes_match per step",
}

_REQUIRE_KERNEL = _os.environ.get("VLLM_COMPAT_IL_REQUIRE_IL_KERNEL") == "1"

# ---------------------------------------------------- L-piecewise capture mode
# from_torch performs an ic-runtime C call per invocation (C.from_blob +
# _memory.register) — runtime-stream work INSIDE a CUDA-graph capture raises
# cudaErrorStreamCaptureImplicit (observed 2026-12-13). In capture mode the
# ruleset swaps it for a pure-python stand-in: the captured regions stay
# torch-only (design law 1), the stand-in unwraps via .to_torch() everywhere
# the frozen-file/piecewise consumers need it.
_CAPTURE = False


class _CaptureTensor:
    """Pure-python stand-in for the shim wrapper during graph capture."""
    __slots__ = ("_t",)

    def __init__(self, t):
        self._t = t

    def to_torch(self):
        return self._t

    def contiguous(self):
        return self._t.contiguous()


def set_capture_mode(flag):
    global _CAPTURE
    _CAPTURE = bool(flag)


def set_capture_position(pos):
    """Host-known position for capture-mode rope (the runner sets it before
    recording; the cached cos/sin rows are baked into the graph)."""
    _CAPTURE_POS[0] = int(pos)


_FT_OWNERS = []


def from_torch(t):
    if _CAPTURE:
        ft = _CaptureTensor(t)
    else:
        ft = _from_torch_ic(t)
    # P20 (2026-12-15): keep the torch tensor ALIVE as long as the facade
    # wrapper is referenced — infinitorch's from_torch wraps the storage
    # without holding the owner, so the wrapper could point at freed and
    # recycled memory (use-after-free -> nondeterministic corruption).
    try:
        ft._torch_owner = t
    except Exception:
        _FT_OWNERS.append(t)
    return ft


# ------------------------------------------------ TP4 sharding rules (L-tp4)
# The M15b `il_engine`-lowering surface, ruleset edition. When the hosting
# engine hands the ruleset tensor_parallel_size > 1 the vendored model must
# build and run SHARDED. Mechanics (W0 study, m9_parallel/m9ccl/captured_tp —
# all gate-proven on this stack M9-M12):
#   * world/devices come from m9_parallel.M9ParallelConfig; install_tp() is
#     called BEFORE bind_vendored_model (the model module reads tp_size at
#     IMPORT — vllm_qwen3_model_v3 line 56).
#   * rank + collective are THREAD-LOCAL (one rank thread per card — the
#     captured_tp M14 pattern); _TP_TLS.rank/.coll set by each rank thread.
#   * shard slicing by constructor-declared markers (`_tp_shard`), the
#     captured_tp _SHARD_PLAN semantics: column dim0 / row dim1 /
#     replicated-skip. q/k/v arrive ALREADY divided by the model file
#     (vllm_qwen3_model_v3 lines 97-110); MLP gate/up and o_proj/down arrive
#     as FULL totals and are divided here.
#   * embed_tokens + lm_head stay REPLICATED and tied (captured_tp _REPL_PLAN
#     deviation recorded): full logits per rank, local argmax — every rank
#     computes the identical token; cross-rank vote equality is the integrity
#     check (M9-M12 votes_match). Follow-on micro-lever: L-vocabshard.
#   * collectives: m9ccl CCL allreduce after o_proj/down_proj (2/layer);
#     HCCL syncs internally per call (m9_tp4_model.py line 179).
import threading as _threading

_TP_TLS = _threading.local()      # rank thread view: .rank, .coll
_TP_CFG = None                    # shared M9ParallelConfig (tp/devices)
_TP_INTER_TOTAL = None            # hf intermediate_size (the col/row marker)
_DEC_PLAN = None                  # DEC-M1 shard plan table (None = legacy)
_DEC_PLAN_STATS = {"plan": 0, "legacy": 0, "miss": 0}


def _tp_world():
    return int(_TP_CFG.tp_size) if _TP_CFG is not None else 1


def _tp_rank():
    r = getattr(_TP_TLS, "rank", None)
    if r is None:
        raise RuntimeError(
            "TP rank read outside a rank thread — install_tp/_rank_thread "
            "contract broken")
    return int(r)


def _tp_allreduce(t):
    """Blocking in-place HCCL allreduce on the rank's collective (TP>1)."""
    coll = getattr(_TP_TLS, "coll", None)
    if coll is None:
        raise RuntimeError(
            "TP collective used before the rank thread installed it")
    return coll.allreduce(t.contiguous(), op="sum")


def begin_rank_thread(rank, collective):
    """Rank-thread entry (called by the hosting engine's rank thread before
    any model construction): installs the thread-local rank + collective."""
    _TP_TLS.rank = int(rank)
    _TP_TLS.coll = collective


class TorchDistCollective:
    """L-procspine collective over torch.distributed (the mars fork's nccl
    backend — probe-verified 4-process bf16 allreduce 2026-12-13). One PG per
    rank PROCESS; blocking calls; in-place sum on the rank's card. The m9
    uid-file cross-process CCL bootstrap SEGFAULTS on this stack (all 4 ranks,
    together — bisected 2026-12-13), so processes-mode rides torch.distributed;
    the m9ccl CclCollective stays for threads-mode (same-process, proven)."""

    _T = {"n": 0, "us": []}

    def __init__(self, rank=None):
        self.rank = rank

    def allreduce(self, t, op="sum"):
        import torch.distributed as _td
        import os as _os
        if op != "sum":
            raise ValueError("TorchDistCollective: only op='sum' is wired")
        if _os.environ.get("INFINITORCH_M15_AR_TIMING") == "1":
            import torch as _t
            e0 = _t.cuda.Event(enable_timing=True)
            e1 = _t.cuda.Event(enable_timing=True)
            e0.record()
            _td.all_reduce(t)
            e1.record()
            TorchDistCollective._T["us"].append((e0, e1))
            TorchDistCollective._T["n"] += 1
            if TorchDistCollective._T["n"] >= 48:
                _t.cuda.synchronize()
                xs = [a.elapsed_time(b) * 1000.0
                      for a, b in TorchDistCollective._T["us"]]
                print(f"AR_TIMING rank={self.rank}: n={len(xs)} "
                      f"avg={sum(xs)/len(xs):.1f}us min={min(xs):.1f} "
                      f"max={max(xs):.1f}", flush=True)
                TorchDistCollective._T["us"] = []
                TorchDistCollective._T["n"] = 0
            return t
        _td.all_reduce(t)
        return t


# ---------------------------------------------------------- L-maskcache
_SCORES_MASK_CACHE = {}


def _scores_out_tp(q4, k_hist, v_hist, q_len, t0, num_heads, num_kv_heads,
                   head_dim, scaling):
    """L-maskcache: vllm_compat_v3._scores_out VERBATIM (HF-exact op order)
    with the additive causal mask CACHED per (q_len, t_tot, dtype, device) —
    bitwise-identical values, ~5 dispatches + 2 allocations saved per layer
    per decode step (~180 ops/step at 36 layers). The cache holds bf16/int64
    masks only; cleared wholesale past 4200 entries (bounded memory)."""
    B = 1
    query_states = q4.view(B, q_len, num_heads, head_dim).transpose(1, 2)
    key_states = k_hist[: t0 + q_len].view(B, t0 + q_len, num_kv_heads,
                                           head_dim).transpose(1, 2)
    value_states = v_hist[: t0 + q_len].view(B, t0 + q_len, num_kv_heads,
                                             head_dim).transpose(1, 2)
    n_rep = num_heads // num_kv_heads
    if n_rep > 1:
        b, kvh, tt, d = key_states.shape
        key_states = key_states[:, :, None, :, :].expand(
            b, kvh, n_rep, tt, d).reshape(b, kvh * n_rep, tt, d)
        value_states = value_states[:, :, None, :, :].expand(
            b, kvh, n_rep, tt, d).reshape(b, kvh * n_rep, tt, d)
    t_tot = t0 + q_len
    min_val = _torch.finfo(query_states.dtype).min
    ck = (q_len, t_tot, str(query_states.dtype), query_states.device.index)
    causal_mask = _SCORES_MASK_CACHE.get(ck)
    if causal_mask is None:
        base = _torch.full((q_len, t_tot), min_val,
                           device=query_states.device,
                           dtype=query_states.dtype)
        keep = _torch.arange(t_tot, device=query_states.device).view(1, -1) <= \
            _torch.arange(t_tot - q_len, t_tot,
                          device=query_states.device).view(-1, 1)
        causal_mask = base.masked_fill(keep, 0.0).unsqueeze(0).unsqueeze(0)
        if len(_SCORES_MASK_CACHE) > 4200:
            _SCORES_MASK_CACHE.clear()
        _SCORES_MASK_CACHE[ck] = causal_mask
    attn_weights = _torch.matmul(query_states, key_states.transpose(2, 3)) \
        * scaling
    attn_weights = attn_weights + causal_mask
    attn_weights = _F.softmax(attn_weights, dim=-1, dtype=_torch.float32) \
        .to(query_states.dtype)
    attn_output = _torch.matmul(attn_weights, value_states)      # [B,H,T,D]
    return attn_output.transpose(1, 2).reshape(q_len, num_heads * head_dim)


def install_tp(cfg, inter_total, tp_plan=None):
    """L-tp4 entry: install the rank-shared TP config and shadow the TP1
    linear impls the model file binds at import. `cfg` needs `.tp_size`
    (an m9_parallel.M9ParallelConfig or a TPConfig); rank/collective are
    per-thread. TP1 callers never call this — the module stays
    byte-equivalent legacy.

    DEC-M1 (seam 2): `tp_plan` — an optional infinitorch.dist_plan spec
    table; when installed, TPLinear resolves its kind from the table with
    the legacy size-equality as the counted fallback (identity default:
    install_tp callers that pass nothing get today's behavior exactly)."""
    global _TP_CFG, _TP_INTER_TOTAL, Linear, RowParallelLinear, _scores_out, \
        RMSNorm, get_rope, _DEC_PLAN
    if int(cfg.tp_size) <= 1:
        raise ValueError("install_tp is for tp>1; TP1 keeps the legacy path")
    _TP_CFG = cfg
    _TP_INTER_TOTAL = int(inter_total)
    _DEC_PLAN = tp_plan
    Linear = TPLinear                       # noqa: F811 — the shadow IS the lever
    RowParallelLinear = TPRowParallelLinear  # noqa: F811
    _scores_out = _scores_out_tp            # noqa: F811 — L-maskcache
    RMSNorm = TPRMSNorm                     # noqa: F811 — L-normfuse
    get_rope = _tp_get_rope                 # noqa: F811 — L-ropecache


class TPConfig:
    """Light rank-shared config for install_tp when m9_parallel is not in
    play (processes mode) — .tp_size is the only field the ruleset reads;
    compat_view() mirrors M9ParallelConfig's (install_into_compat consumes it)."""

    def __init__(self, tp_size, rank=0, devices=None):
        self.tp_size = int(tp_size)
        self.rank = int(rank)
        self.devices = list(devices) if devices else list(range(self.tp_size))

    def compat_view(self):
        return {"tp_size": self.tp_size, "rank": self.rank,
                "is_first_rank": self.rank == 0,
                "is_last_rank": True}  # no PP: every rank computes logits


class TPRMSNorm(nn.Module):
    """L-normfuse: single-dispatch F.rms_norm (the mars torch 2.10 fused ATen)
    replacing the v3 8-op fp32 chain. Probe 2026-12-13: BITWISE EQUAL to the
    chain (max abs diff 0.0 at bf16) and ~10x faster per call (0.1896 ->
    0.0194 ms) — no numerics risk, pure dispatch saving (~145 calls/token)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = _torch.ones(dim, dtype=_torch.bfloat16, device=_DEV)
        self.eps = eps
        self._dim = (int(dim),)

    def forward(self, x, residual=None):
        xt = x if isinstance(x, _torch.Tensor) else x.to_torch()
        if residual is not None:
            rt = residual if isinstance(residual, _torch.Tensor) \
                else residual.to_torch()
            xt = xt + rt
            residual_out = from_torch(xt)
        else:
            residual_out = None
        normed = _F.rms_norm(xt, self._dim, self.weight, self.eps)
        out = from_torch(normed)
        return (out, residual_out) if residual is not None else out


# ---------------------------------------------------------- L-ropecache
_ROPE_CACHE = {}          # pos -> (cos_row[head_dim], sin_row[head_dim]) bf16
_CAPTURE_POS = [None]      # host-known capture position (set_capture_position)


def _tp_get_rope(head_dim, max_position, rope_parameters,
                 dual_chunk_attention_config=None):
    """L-ropecache: the HF-exact Qwen3 rotary math with per-position cos/sin
    rows CACHED (bitwise-identical — a row is a deterministic function of the
    position index; pre-cast to bf16 exactly as the chain's per-use cast did).
    Saves the freqs/emb/cos/sin chain (~4 dispatches x 36 layers) and the
    per-use dtype casts (~2 x 2 x 36) ~= 350 dispatches/step."""
    theta = 1000000.0
    rp = rope_parameters or {}
    theta = float(rp.get("rope_theta",
                         rp.get("rope_scaling", {}).get("rope_theta", theta))
                  if isinstance(rp, dict) else theta)
    inv_freq = 1.0 / (theta ** (_torch.arange(
        0, head_dim, 2, dtype=_torch.int64).to(_torch.float32).to(_DEV)
        / head_dim))

    class _TPRotary(nn.Module):
        def forward(self, positions, q, k):
            if _CAPTURE:
                # graph capture: the position is host-known (set_capture_position)
                # — the row is computed host-side from the int key (no D2H in
                # capture). Miss-safe: warmups run in capture mode.
                key = _CAPTURE_POS[0]
                if key is None:
                    raise RuntimeError("capture-mode rope: position not set")
                ent = _ROPE_CACHE.get(key)
                if ent is None:
                    freqs = float(key) * inv_freq
                    emb = _torch.cat((freqs, freqs), dim=-1)
                    ent = (emb.cos().to(_torch.bfloat16),
                           emb.sin().to(_torch.bfloat16))
                    _ROPE_CACHE[key] = ent
                cos = ent[0][None, None, :]
                sin = ent[1][None, None, :]
                cos = ent[0][None, None, :]
                sin = ent[1][None, None, :]
            else:
                pos = positions if isinstance(positions, _torch.Tensor) \
                    else positions.to_torch()
                pos = pos.to(_torch.long).reshape(-1)
                rows_c, rows_s = [], []
                for p in pos.tolist():
                    ent = _ROPE_CACHE.get(p)
                    if ent is None:
                        freqs = float(p) * inv_freq
                        emb = _torch.cat((freqs, freqs), dim=-1)
                        ent = (emb.cos().to(_torch.bfloat16),
                               emb.sin().to(_torch.bfloat16))
                        if len(_ROPE_CACHE) > 8192:
                            _ROPE_CACHE.clear()
                        _ROPE_CACHE[p] = ent
                    rows_c.append(ent[0])
                    rows_s.append(ent[1])
                cos = _torch.stack(rows_c)[:, None, :]     # [T, 1, D]
                sin = _torch.stack(rows_s)[:, None, :]

            def apply(x):
                xt = x if isinstance(x, _torch.Tensor) else x.to_torch()
                flat = xt.shape[-1]
                H = flat // head_dim
                xh = xt.view(xt.shape[0], H, head_dim)
                x1, x2 = xh[..., :head_dim // 2], xh[..., head_dim // 2:]
                rot = _torch.cat((-x2, x1), dim=-1)    # HF rotate_half
                o = xh * cos + rot * sin
                return o.reshape(xt.shape).clone()     # materialize (F-M8-P1-3)

            return apply(q), apply(k)

    return _TPRotary()


class TPLinear(nn.Module):
    """TP-aware HF-named Linear (out, in) on the bridge tier.

    Kind is decided at construction and recorded on the module for the
    loader (`_tp_shard`), per the W0 shape table for Qwen3:
      in  == intermediate_total -> ROW-parallel  (down_proj): local in = in//tp,
             forward ends in one HCCL allreduce;
      out == intermediate_total -> COL-parallel total (gate/up_proj): local
             out = out//tp, no collective (outputs stay sharded);
      otherwise -> COL-parallel LOCAL (q/k/v — the model file already
             divided): full local construct, loader slices checkpoint rows.
    forward mirrors vllm_compat_v3.Linear exactly (F-M8-P1-3 clone discipline
    lives in the callers; the F-M8-P1-8 barrier stays here)."""

    def __init__(self, in_features, out_features, bias=False):
        super().__init__()
        tp = _tp_world()
        self.in_features, self.out_features = in_features, out_features
        # DEC-M1 (seam 2): when a shard plan table is installed, the kind
        # resolves from the plan; a shape the table does not model falls
        # through to the LEGACY decision below (fail-safe, counted). With
        # no plan installed this branch is skipped entirely — the legacy
        # path is byte-identical (identity default; INFINITORCH_DEC_REGISTRY=1
        # installs the plan).
        _kind = None
        if _DEC_PLAN is not None:
            try:
                from infinitorch.dist_plan import resolve_linear as _rl
                _got = _rl(_DEC_PLAN, in_features, out_features, tp,
                           _TP_INTER_TOTAL)
            except Exception:            # plan machinery must never break serve
                _got = None
            if _got is not None:
                _kind = _got[0]
                _DEC_PLAN_STATS["plan"] += 1
            else:
                _DEC_PLAN_STATS["miss"] += 1
        if _kind is None:
            _DEC_PLAN_STATS["legacy"] += 1
            if tp > 1 and in_features == _TP_INTER_TOTAL:
                _kind = "row"             # down_proj
            elif tp > 1 and out_features == _TP_INTER_TOTAL:
                _kind = "col"             # gate/up_proj (total passed)
            else:
                _kind = "col-local"       # q/k/v (already divided)
        # DEC-M2: expert kinds reuse the col/row mechanics (TP-per-expert —
        # expert-col slices expert gate/up rows, expert-row slices down
        # cols); normalize BEFORE the branches so the shape math and the
        # loader marker stay in the two implemented grammars.
        if _kind == "expert-col":
            _kind = "col"
        elif _kind == "expert-row":
            _kind = "row"
        self._tp_shard = (_kind,)
        if _kind == "replicated":
            # DEC-M2 (router class): full construct, NO marker — the loader
            # copies it whole per rank (deterministic top-k everywhere) and
            # the forward carries no collective.
            shape = (out_features, in_features)
        elif _kind == "row":
            local_in = in_features // tp
            self._ckpt_in_total = in_features
            shape = (out_features, local_in)
        elif _kind == "col":
            local_out = out_features // tp
            self._ckpt_out_total = out_features
            shape = (local_out, in_features)
        else:
            self._ckpt_out_total = out_features * tp
            shape = (out_features, in_features)
        self.weight = _torch.empty(shape, dtype=_torch.bfloat16, device=_DEV)
        _torch.nn.init.zeros_(self.weight)
        if bias:
            self.bias = _torch.zeros(shape[0], dtype=_torch.bfloat16,
                                     device=_DEV)

    def forward(self, x):
        xt = x if isinstance(x, _torch.Tensor) else x.to_torch()
        out = xt @ self.weight.t()
        if "bias" in self._parameters:
            out = out + self._parameters["bias"]
        if self._tp_shard[0] == "row":
            out = _tp_allreduce(out)
        # L-syncbarrier: the per-linear device-wide sync moved to ONE sync per
        # step (face.step, before the logit read) — measured 0.067 ms/op
        # x ~252 Linears/token. Ordering inside the step is enforced by the
        # fail-loud gates (cross-rank votes, e2e sanity).
        return from_torch(out)

    def forward_partial(self, x):
        """L-piecewise: the row-parallel GEMM WITHOUT the collective — the
        captured runner performs the eager AR between segment replays."""
        xt = x if isinstance(x, _torch.Tensor) else x.to_torch()
        out = xt @ self.weight.t()
        if "bias" in self._parameters:
            out = out + self._parameters["bias"]
        return out


class TPRowParallelLinear(nn.Module):
    """o_proj: row-parallel over the attention-head dim. The model file passes
    the FULL in_features (total heads * head_dim); the weight holds this
    rank's input shard and the forward reduces partial sums via HCCL."""

    def __init__(self, in_features, out_features, bias=False, quant_config=None,
                 prefix=""):
        super().__init__()
        tp = _tp_world()
        self.in_features, self.out_features = in_features, out_features
        self._tp_shard = ("row",)
        self._ckpt_in_total = in_features
        local_in = in_features // tp
        self.weight = _torch.empty(out_features, local_in,
                                   dtype=_torch.bfloat16, device=_DEV)
        _torch.nn.init.zeros_(self.weight)
        if bias:
            self.bias = _torch.zeros(out_features, dtype=_torch.bfloat16,
                                     device=_DEV)

    def forward(self, x):
        xt = x if isinstance(x, _torch.Tensor) else x.to_torch()
        out = xt @ self.weight.t()
        if "bias" in self._parameters:
            out = out + self._parameters["bias"]
        import os as _os
        if _os.environ.get("M3_ARDBG") == "1":
            _c = getattr(self, "_arc", 0)
            self._arc = _c + 1
            try:
                _pre = out.detach().float().cpu()
                print(f"[ARDBG] r{_tp_rank()} c{_c} PRE std={_pre.std().item():.4g} absmax={_pre.abs().max().item():.4g}", flush=True)
            except Exception:
                pass
        out = _tp_allreduce(out)
        if _os.environ.get("M3_ARDBG") == "1":
            try:
                _po = out.detach().float().cpu()
                print(f"[ARDBG] r{_tp_rank()} c{_c} POST std={_po.std().item():.4g} absmax={_po.abs().max().item():.4g}", flush=True)
            except Exception:
                pass
        return from_torch(out), None

    def forward_partial(self, x):
        """L-piecewise: GEMM WITHOUT the collective — the captured runner
        performs the eager AR between segment replays. Returns the raw torch
        partial (the runner's eager AR is in-place on it)."""
        xt = x if isinstance(x, _torch.Tensor) else x.to_torch()
        out = xt @ self.weight.t()
        if "bias" in self._parameters:
            out = out + self._parameters["bias"]
        return out.contiguous()


class TPQwen2MLP(nn.Module):
    """TP edition of the vendored local Qwen2MLP. Installed by
    bind_vendored_model as a HARNESS-SIDE binding (patched between import and
    construction — the same discipline class as the M8 import flip; zero
    model-file edits). Math mirrors the file's forward op-for-op."""

    def __init__(self, hidden_size, intermediate_size, hidden_act="silu",
                 quant_config=None, prefix=""):
        super().__init__()
        self.gate_proj = Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        import os as _os
        _dbg1 = _os.environ.get("M3DBG2") == "1"
        _dn = getattr(self, "_dbg_n", 0)
        if _dbg1:
            self._dbg_n = _dn + 1
        if _dbg1 and _dn == 0:
            try:
                _xf = x.to_torch().detach().float().cpu()
                print(f"[M3DBG2] q2tp IN std={_xf.std().item():.4g} "
                      f"absmax={_xf.abs().max().item():.4g} "
                      f"x0={_xf[0, :4].tolist()} shape={tuple(_xf.shape)}", flush=True)
            except Exception:
                pass
        gate = self.gate_proj(x).to_torch().clone()
        up = self.up_proj(x).to_torch().clone()
        h = _F.silu(gate) * up
        if _dbg1 and _dn == 0:
            try:
                _wg = self.gate_proj.weight
                _wgf = (_wg if isinstance(_wg, _torch.Tensor)
                        else _wg.to_torch()).detach().float()
                print(f"[M3DBG2] q2tp Wg shape={tuple(_wgf.shape)} "
                      f"absmax={_wgf.abs().max().item():.4g} "
                      f"std={_wgf.std().item():.4g} "
                      f"row0={_wgf[0].abs().max().item():.4g} "
                      f"rowlast={_wgf[-1].abs().max().item():.4g}", flush=True)
                print(f"[M3DBG2] q2tp gate={gate.abs().max().item():.4g} "
                      f"gstd={gate.std().item():.4g} "
                      f"up={up.abs().max().item():.4g} hh={h.abs().max().item():.4g} "
                      f"shape={tuple(h.shape)}", flush=True)
            except Exception:
                pass
        out = self.down_proj(from_torch(h.contiguous()))
        if _dbg1 and _dn == 0:
            try:
                _o = out[0] if isinstance(out, tuple) else out
                _of = _o.to_torch().detach().float().cpu()
                print(f"[M3DBG2] q2tp OUT absmax={_of.abs().max().item():.4g} "
                      f"std={_of.std().item():.4g} tuple={isinstance(out, tuple)} "
                      f"shape={tuple(_of.shape)} x0={_of[0, :4].tolist()}", flush=True)
            except Exception:
                pass
        return out


def dec_plan_stats():
    """DEC-M1 identity telemetry: plan-driven vs legacy-fallback Linear
    resolutions since install_tp. `miss`/`legacy` > 0 under a plan means a
    shape the table does not model — surfaced in the rank INIT log."""
    return dict(_DEC_PLAN_STATS)


def serve_surface_decline(hf_cfg, model_dir, loader_rules=None):
    """GG serve-surface gate: classify the checkpoint against the implemented
    (dense ruleset) surface BEFORE any device allocation or weight load.

    DEC-M1 (seam 3): `loader_rules` — an optional infinitorch.loader_plan
    rule table; when given, the mapped-key set is BUILT from the rules
    (classify_keys) instead of the hard-coded dense set below. Dense
    identity is gated locally: rules-classification == hard-coded
    classification on a dense key list. DEC-M2 lifts MoE by appending the
    rule rows — the gate's code does not change again.

    Returns [] when every checkpoint key maps to an implemented parameter
    (dense Qwen3 — zero behavior change). Otherwise records each
    not-implemented kernel/feature class through the NI ledger
    (INFINITORCH_NI_LEDGER) and raises ShimNotImplemented with the deduped
    list — fail-closed, never a silent dense interpretation of a foreign
    checkpoint. CPU-only: reads the checkpoint INDEX, never tensors."""
    import json as _json
    import os as _os
    import re as _re
    from infinitorch.ni import record as _ni_record
    from infinitorch.ni import ShimNotImplemented as _ShimNI
    idxp = _os.path.join(model_dir, "model.safetensors.index.json")
    if not _os.path.exists(idxp):
        return []                       # single-file ckpt: dense Qwen3 sizes
    # M3P.1: the P13 operator flag RETIRED - minicpm5_moe serving goes
    # through the registry path (INFINITORCH_DEC_REGISTRY=1), whose
    # rule-driven classification replaces this env side channel (no
    # second mechanism; the legacy path now declines minicpm5
    # fail-closed, by design).
    if loader_rules is not None:
        from infinitorch.loader_plan import classify_keys as _classify
        idx0 = _json.load(open(idxp))
        mapped0, unmapped0 = _classify(list(idx0["weight_map"].keys()),
                                       loader_rules)
        mapped = set(mapped0.keys())
        classes = {cls: list(ks) for cls, ks in unmapped0.items()}
        keys = list(idx0["weight_map"].keys())
        NL = None                        # rule table needs no layer count
        keys = list(_json.load(open(idxp))["weight_map"].keys())
        classes = {cls: list(ks) for cls, ks in unmapped0.items()}
    else:
        NL = int(hf_cfg.num_hidden_layers)
        qkv_bias = bool(getattr(hf_cfg, "qkv_bias", False))
        tied = bool(getattr(hf_cfg, "tie_word_embeddings", False))
        mapped = {"model.embed_tokens.weight", "model.norm.weight"}
        if not tied:
            mapped.add("lm_head.weight")
        for i in range(NL):
            p = f"model.layers.{i}."
            mapped.update(p + s for s in (
                "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                "input_layernorm.weight", "post_attention_layernorm.weight",
                "mlp.gate_proj.weight", "mlp.up_proj.weight",
                "mlp.down_proj.weight"))
            if qkv_bias:
                mapped.update(p + b for b in ("self_attn.q_proj.bias",
                                              "self_attn.k_proj.bias",
                                              "self_attn.v_proj.bias"))
        idx = _json.load(open(idxp))
        keys = list(idx["weight_map"].keys())
        classes = {}
        for k in keys:
            if k in mapped:
                continue
            m = _re.match(r"model\.layers\.(\d+)\.mlp\.(.*)", k)
            if m and m.group(2) == "gate.weight":
                cls = "moe.router/softmax_topk_route"
            elif m and m.group(2).startswith("experts."):
                cls = "moe.experts/grouped_gemm"
            elif m:
                cls = "moe.dispatch/token_expert_scatter_gather"
            else:
                cls = "unknown/" + k.rpartition(".")[2]
            classes.setdefault(cls, []).append(k)
    if not classes:
        return []
    rows = []
    for cls, ks in sorted(classes.items()):
        if cls == "moe.router/softmax_topk_route":
            reason = ("router = softmax(x @ W^T) -> top-k expert ids + "
                      "normalized weights; no implemented path")
            hint = ("index-sort + segment boundaries on the bridge "
                    "(correctness-first); fused router kernel later")
        elif cls == "moe.experts/grouped_gemm":
            reason = "grouped expert GEMMs; no per-expert/grouped path"
            hint = ("bridge loop per expert (correctness-first); "
                    "grouped-GEMM kernel is the perf follow-up")
        elif cls == "moe.dispatch/token_expert_scatter_gather":
            reason = "token->expert dispatch + weighted combine unimplemented"
            hint = "scatter-add on the bridge (index_add_) first; fused later"
        else:
            reason = "checkpoint key maps to no implemented parameter"
            hint = "serve the dense Qwen3 checkpoint this seam implements"
        _ni_record(cls.split("/")[0], cls.split("/")[1], kind="feature",
                   reason=reason, hint=hint,
                   detail=f"{len(ks)} checkpoint keys unmapped")
        rows.append({"class": cls, "keys": len(ks), "reason": reason,
                     "hint": hint})
    mt = "unknown"
    cfgp = _os.path.join(model_dir, "config.json")
    if _os.path.exists(cfgp):
        mt = _json.load(open(cfgp)).get("model_type", mt)
    total = sum(r["keys"] for r in rows)
    print(f"SERVE_SURFACE_DECLINE model_type={mt} ckpt_keys={len(keys)} "
          f"dense_params={len(mapped)} unmapped={total} -> "
          f"{len(rows)} kernels/features not implemented:", flush=True)
    for r in rows:
        print(f"  {r['class']}  hits={r['keys']}  hint={r['hint']}",
              flush=True)
    raise _ShimNI(
        "serve", f"model_type={mt}", kind="feature",
        reason=f"{len(rows)} kernels/features not implemented "
               f"({total} checkpoint keys unmapped)",
        hint="; ".join(r["class"] for r in rows),
        detail=f"model_dir={model_dir}")


def load_tp_weights(model, model_dir):
    """L-tp4 loader: HF checkpoint -> per-rank shard state_dict, strict parity
    per rank (B4 gate), fail-loud on unmapped keys (M14 lesson).

    Slicing per module markers set by the TP constructors:
      ("col-local",) -> checkpoint rows [r*local, (r+1)*local)   (q/k/v)
      ("col",)       -> checkpoint rows [r*local, (r+1)*local)   (gate/up;
                        constructor verifies ckpt rows == _ckpt_out_total)
      ("row",)       -> checkpoint cols [r*local, (r+1)*local)   (o/down)
      no marker      -> replicated full copy                     (norms/embed)
    lm_head absent from the checkpoint is expected (tied embeddings)."""
    import json as _json
    from safetensors import safe_open
    tp = _tp_world()
    r = _tp_rank()
    paths = {p: mod for p, mod in model.named_modules() if p}
    idxp = _os.path.join(model_dir, "model.safetensors.index.json")
    shards = (sorted(set(_json.load(open(idxp))["weight_map"].values()))
              if _os.path.exists(idxp) else ["model.safetensors"])
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    sd = {}
    n = 0
    for shard in shards:
        with safe_open(_os.path.join(model_dir, shard), framework="pt",
                       device="cpu") as f:
            for key in f.keys():
                path, _, leaf = key.rpartition(".")
                if path == "lm_head" and tied:
                    continue
                mod = paths.get(path)
                if mod is None or leaf not in getattr(mod, "_parameters", {}):
                    raise RuntimeError(f"unmapped checkpoint key: {key}")
                tgt = mod._parameters[leaf]
                val = f.get_tensor(key)
                marker = getattr(mod, "_tp_shard", None)
                if marker is not None and tp > 1 and \
                        marker[0] != "replicated":
                    kind = marker[0]
                    local = (tgt.shape[1] if kind == "row" else tgt.shape[0])
                    off = r * local
                    if kind == "row":
                        ck_total = getattr(mod, "_ckpt_in_total")
                        if int(val.shape[1]) != ck_total:
                            raise RuntimeError(
                                f"{key}: ckpt in {tuple(val.shape)} != "
                                f"expected total {ck_total}")
                        val = val[:, off:off + local].contiguous()
                    else:
                        ck_total = getattr(mod, "_ckpt_out_total", None)
                        if ck_total is not None and \
                                int(val.shape[0]) != ck_total:
                            raise RuntimeError(
                                f"{key}: ckpt rows {tuple(val.shape)} != "
                                f"expected total {ck_total}")
                        val = val[off:off + local].contiguous()
                with _torch.no_grad():
                    tgt.copy_(val.to(tgt.dtype))
                n += 1
    _torch.cuda.synchronize()
    return n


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
        table_dev = _to_torch(block_tables).reshape(-1)[:used_blocks].to(_torch.int32)
        table = table_dev.tolist()
        slots_flat = _to_torch(slot_mapping).reshape(-1)
        self._ctx = {
            "slots": slots,
            "slots_t": slots_flat,  # L-piecewise: device slot indices
            "table": [int(b) for b in table],
            "table_t": table_dev,   # L-piecewise: device tensor — capture-safe gather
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
        _dev = ic.device(_DEV_TYPE, dev_idx)._underlying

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
                      _Dev(_DEV_TYPE, dev_idx))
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
        import os as _os_dbg
        _dbg = (_os_dbg.environ.get("FF_DBG_ATTN", "0") == "1"
                and not _CAPTURE)  # never inside a captured region (D2H)
        qt = _to_torch(q)
        if _dbg:
            print(f"[ff-attn] L{self.layer_idx} IN t0={ctx.get('t0')} "
                  f"T={qt.shape[0]}", flush=True)
        T = qt.shape[0]
        k4 = _to_torch(k).view(T, self.num_kv_heads, self.head_dim)
        v4 = _to_torch(v).view(T, self.num_kv_heads, self.head_dim)
        pool_k, pool_v = self.pool_views(self.layer_idx)  # [NB,BS,KVH,D] views
        slots_t = ctx.get("slots_t")
        if slots_t is not None:
            # L-piecewise: device-index scatter — capturable, and correct for
            # ANY position whose graphs replay (baked python-int slots would
            # append at the CAPTURE-time position's slot — wrong KV).
            # FF-M2c ROOT CAUSE (found 2026-12-14): the block size axis is
            # shape[1] in the (NB, BS, KVH, D) pool layout — shape[2] is KVH.
            # slot//KVH scattered KV into wrong blocks from slot 2 onward
            # (self-consistent across piecewise/face/captured, so every parity
            # gate stayed green) and at slot 256 wrote block 128 == NB → the
            # out-of-bounds illegal access (the serving p=256 SIGABRT, both
            # eager and captured arms).
            bs = pool_k.shape[1]
            b_t = (slots_t // bs).to(_torch.int64)
            o_t = (slots_t % bs).to(_torch.int64)
            if _dbg:
                print(f"[ff-attn] L{self.layer_idx} append "
                      f"b={b_t.tolist()} o={o_t.tolist()} "
                      f"pool={tuple(pool_k.shape)}", flush=True)
            pool_k[b_t, o_t] = k4
            pool_v[b_t, o_t] = v4
            if _dbg:
                print(f"[ff-attn] L{self.layer_idx} append DONE", flush=True)
        else:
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
            table = ctx.get("table_t")
            if table is None:
                table = ctx["table"]
            if _dbg:
                print(f"[ff-attn] L{self.layer_idx} gather "
                      f"table={table.tolist() if hasattr(table, 'tolist') else table}",
                      flush=True)
            kh = pool_k[table].reshape(-1, self.num_kv_heads, self.head_dim)
            vh = pool_v[table].reshape(-1, self.num_kv_heads, self.head_dim)
            if _dbg:
                _kf = kh.float()
                _vf = vh.float()
                _t16 = int(ctx.get("t0", 0)) + T
                _k16 = _kf[:_t16]
                _v16 = _vf[:_t16]
                _qf = qt.float()
                print(f"[ff-attn] L{self.layer_idx} gather DONE "
                      f"rows={kh.shape[0]} kh16_absmax={_k16.abs().max().item():.4g} "
                      f"kh16_std={_k16.std().item():.4g} "
                      f"vh16_absmax={_v16.abs().max().item():.4g} "
                      f"q_absmax={_qf.abs().max().item():.4g} "
                      f"q_std={_qf.std().item():.4g}", flush=True)
            out = _scores_out(qt.view(T, self.num_heads, self.head_dim),
                              kh, vh, T, ctx["t0"], self.num_heads,
                              self.num_kv_heads, self.head_dim, self.scaling)
            if _dbg:
                _of = out.float()
                print(f"[ff-attn] L{self.layer_idx} OUT absmax={_of.abs().max().item():.4g} "
                      f"std={_of.std().item():.4g}", flush=True)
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

    def bind_vendored_model(self, vendored_model=None):
        """M8 import-flip, HARNESS-side (zero model-file edits): publish this
        module as `vllm_compat_v3`, THEN import the vendored file — its
        `Attention` binds to the ruleset selector above.

        DEC-M2: `vendored_model` — the registry bundle's vendored module
        name ("vllm_qwen3_moe_model_v3" for qwen3_moe); None/absent keeps
        the dense import (identity). The MoE file imports the dense twin
        (Qwen3Attention/Qwen2MLP), so the dense module is imported first.

        L-tp4 (TP>1): before the flip, point the shared vllm_compat_v3 TP
        stubs at the installed M9 config (the model module reads tp_size at
        IMPORT); after import, patch the file's local TP1 Qwen2MLP with the
        TP edition — both bindings are harness-side, the same discipline
        class as the flip itself."""
        if _TP_CFG is not None and _TP_CFG.tp_size > 1:
            import m9_parallel as _m9p
            _v3 = _sys.modules.get("vllm_compat_v3")
            if _v3 is not None:
                _m9p.install_into_compat(_v3, _TP_CFG)
                # no pipeline in this design: embed/lm_head are replicated and
                # EVERY rank computes logits — all ranks are "last rank"
                # (install_into_compat stamps the cfg0 rank-0 view; fix it up)
                _grp = getattr(_v3, "_PP", None)
                if _grp is not None:
                    _grp.is_first_rank = True
                    _grp.is_last_rank = True
        _sys.modules["vllm_compat_v3"] = _sys.modules[__name__]
        import importlib as _importlib
        target = vendored_model or "vllm_qwen3_model_v3"
        if target != "vllm_qwen3_model_v3":
            # the MoE twin imports Qwen3Attention/Qwen2MLP from the dense
            # module — import it first so the flip covers both
            _importlib.import_module("vllm_qwen3_model_v3")
        mod = _importlib.import_module(target)
        if _TP_CFG is not None and _TP_CFG.tp_size > 1:
            mod.Qwen2MLP = TPQwen2MLP  # harness-side TP binding (no file edit)
        if "minicpm5" in target:
            cls_name = "MiniCPM5MoEForCausalLM"
        else:
            cls_name = ("Qwen3MoeForCausalLM" if "moe" in target
                        else "Qwen3ForCausalLM")
        self.model = getattr(mod, cls_name)(vllm_config=self.vllm_config)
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
        if _TP_CFG is not None:
            # L-syncbarrier: the step's ONE device sync — every queued GEMM
            # (hcblas streams) must complete before the logit read below
            _torch.cuda.synchronize()
        return greedy_argmax(logits)

    def capture_policy(self):
        return self.CAPTURE_POLICY


# shim-side module builder hook (v3 parity — same contract, same flip rules)
def set_shim_torch(shim):
    global it
    it = shim
