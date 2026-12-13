"""ShimInferEngine — M15 W3′: the M4-S1 seam brought to the M15 confirmed
spec (notes/M15-provider-interface-sketch.md, operator-confirmed 2026-12-12;
route L1: the vendor's own model_backend=="shim" slot, model_runner.py
M4-S1/W13 — "duck-typed; C++ path below stays the default/fallback").

Contract (frozen, M4-S1 §2 — UNCHANGED):
  properties: model_type, dtype, eos_token_id, hf_config (dict-shaped for
              the llm.py paged path)
  forward(**model_input) -> object with .to_numpy()   (sampled ids; greedy;
              model_runner does .to_numpy().tolist())

M15 internals (the deltas vs the M4-S1 engine — PLAN-M15 v5, W3′):
  - instance switch INFINITORCH_M15_INSTANCE=vllm|hf (default vllm):
      vllm — the vLLM-shim instance via the vllm_compat_il RULESET
             (RulesetProviderFace: B1–B5 per the confirmed spec; zero
             model-file edits; the harness-side import flip)
      hf   — the HF-bound instance (infinitorch.hf.models.qwen3.
             from_modeling_file; weights loaded here — from_modeling_file
             binds structure/config only)
  - paged pool: the gm84 pieces (bind_shim_pool, canonical IL layout, the
    stable pool_source per F-M8-P1-7), sized from the engine's
    PagedKVCacheConfig; pool bound BEFORE any model build (F-M8-P1-6)
  - E1: the processor bundle (INFINILM_SHIM_BACKEND=1) consumed verbatim;
    block tables use the engine-shaped CONTIGUOUS virtual mapping (the
    scheduler's physical ids are bookkeeping-only — recorded in
    artifacts/m15/m15_e2_kernel/, S2 note)
  - E2: the exposed mha_kvcache op bound for decode steps (prefill stays
    on the ruleset score-math fallback per the F-M9-8a rule)
  - regime: graphs-off, B=1, TP1 (committed M15)

Standing rules honored: fail-loud guards (M4 Rule 5); greedy-only
(top_k<=1); INFINILM_MARS_GEMM_BACKEND=infiniops self-set (bug B1).
"""
import json
import os
import sys
import time

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("INFINILM_SHIM_BACKEND", "1")

_SELF_DIR = os.path.dirname(os.path.abspath(__file__))
if _SELF_DIR not in sys.path:
    sys.path.insert(0, _SELF_DIR)
_TESTS = os.path.join(_SELF_DIR, "tests")
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

_DEV = int(os.environ.get("INFINITORCH_M15_DEV", "0"))
_INSTANCE = os.environ.get("INFINITORCH_M15_INSTANCE", "vllm")
_EOS_IDS = (151645, 151643)
_DEFAULT_NUM_BLOCKS = 128
_DEFAULT_BLOCK_SIZE = 256


def _log(msg):
    print("[m15-seam]", msg, flush=True)


class _Ids:
    """The M4-S1 return wrapper: model_runner does .to_numpy().tolist()."""

    def __init__(self, ids):
        self.ids = list(ids)

    def to_numpy(self):
        import numpy as np
        return np.array([self.ids], dtype=np.int64)


def _to_cuda(model, idx=_DEV):
    """Template modules may default to CPU; move weights to the card."""
    import torch as _torch
    dev = _torch.device(f"cuda:{idx}")
    n = 0
    for name, mod in model.named_modules():
        for leaf in ("weight", "bias"):
            t = getattr(mod, leaf, None)
            if isinstance(t, _torch.Tensor) and t.device != dev:
                setattr(mod, leaf, t.to(dev))
                n += 1
    _torch.cuda.synchronize()
    return n


def _load_hf_bound(model, model_dir):
    """HF checkpoint -> template modules by path (HF-named 1:1); tied
    lm_head re-tied by sharing the loaded embedding. Fail-loud on unmapped
    keys (the M14 loader lesson)."""
    import json as _json
    import torch as _torch
    from safetensors import safe_open
    paths = {p: mod for p, mod in model.named_modules() if p}
    idxp = os.path.join(model_dir, "model.safetensors.index.json")
    shards = (sorted(set(_json.load(open(idxp))["weight_map"].values()))
              if os.path.exists(idxp) else ["model.safetensors"])
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    n = 0
    skipped = []
    for shard in shards:
        with safe_open(os.path.join(model_dir, shard), framework="pt",
                       device="cpu") as f:
            for key in f.keys():
                path, _, leaf = key.rpartition(".")
                if path == "lm_head" and tied:
                    continue
                mod = paths.get(path)
                if mod is None or leaf not in getattr(mod, "_parameters", {}):
                    skipped.append(key)
                    continue
                tgt = mod._parameters[leaf]
                val = f.get_tensor(key).to(
                    _torch.device("cuda") if tgt.is_cuda
                    else _torch.device("cpu"))
                if getattr(mod, "_w_is_wT", False) and leaf == "weight":
                    tgt.copy_(val.t())
                else:
                    tgt.copy_(val)
                n += 1
    if skipped:
        raise RuntimeError(
            f"unmapped checkpoint keys ({len(skipped)}): {sorted(skipped)[:8]}")
    if tied and hasattr(model, "lm_head"):
        model.lm_head.weight = model.model.embed_tokens.weight
    import torch as _torch
    _torch.cuda.synchronize()
    return n


def _cfg_int(obj, name, default=0):
    v = getattr(obj, name, None)
    if callable(v):
        v = v()
    return int(v) if v is not None else default


class ShimInferEngine:
    def __init__(self, config, cache_config=None):
        import torch as _torch
        from infinitorch.nn.modules import set_param_dtype

        self._cfg = config
        self._instance = _INSTANCE
        model_dir = config.model_path
        num_blocks = (_cfg_int(cache_config, "num_blocks")
                      or _cfg_int(config, "num_blocks")
                      or _DEFAULT_NUM_BLOCKS)
        block_size = (_cfg_int(cache_config, "block_size")
                      or _cfg_int(config, "block_size")
                      or _DEFAULT_BLOCK_SIZE)
        set_param_dtype(_torch.bfloat16)

        import infinitorch as it
        it.cuda.set_device(_DEV)

        # ic runtime registration ORDER fix: when infinilm's llm stack
        # imports first, the ic context singleton initializes without mars
        # entries and from_torch's empty() then asserts
        # (getOrCreateRuntimeLocked, context_impl.cc:47). The official
        # creation call is ic.context.set_device — the shim's
        # it.cuda.set_device does not reach it.
        import infinicore as _ic
        try:
            _ic.context.set_device(_ic.device("mars", _DEV))
            _log(f"ic runtime registered via context.set_device "
                 f"for mars:{_DEV}")
        except Exception as _e:  # noqa: BLE001 — warm is best-effort
            _log(f"ic runtime warm SKIPPED: {_e!r}")

        from transformers import AutoTokenizer, Qwen3Config
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        hf_cfg = Qwen3Config.from_pretrained(model_dir)
        with open(os.path.join(model_dir, "config.json")) as fh:
            self.hf_config = json.load(fh)  # dict-shaped (llm.py paged path)

        if self._instance == "vllm":
            # ---- pool FIRST (F-M8-P1-6), then the ruleset instance -------
            sys.path.insert(0, _TESTS)
            import m8_vllm_paged as m8
            import vllm_compat_il as vc_il  # imports real v3 for shared math
            t0 = time.time()
            self._svc = m8.M8PagedKV(None, hf_cfg.num_hidden_layers)
            self._svc.bind_shim_pool(num_blocks, block_size,
                                     hf_cfg.num_key_value_heads,
                                     hf_cfg.head_dim, _DEV)
            sys.modules["vllm_compat_v3"] = vc_il       # harness-side flip
            sys.modules.pop("vllm_qwen3_model_v3", None)
            self._face = vc_il.RulesetProviderFace(
                hf_cfg, self._svc, self._svc.layer_views,
                max_len=4096, block_size=block_size)
            self._face.bind_vendored_model()
            m8.load_model_weights(self._face.model, model_dir)
            if os.environ.get("INFINITORCH_M15_E2", "1") == "1":
                self._face.kernels.bind_from_pool(dev_idx=_DEV)
            _torch.cuda.synchronize()
            _log(f"instance V (ruleset) up {time.time() - t0:.0f}s — pool "
                 f"{num_blocks}x{block_size}, E2="
                 f"{self._face.kernels.decode_available}")
        elif self._instance == "hf":
            from infinitorch.hf.models import qwen3 as hq
            t0 = time.time()
            hf_modeling = os.environ.get(
                "INFINITORCH_M15_HF_MODELING",
                "/opt/conda/lib/python3.10/site-packages/transformers/models/"
                "qwen3/modeling_qwen3.py")
            self._model, prov = hq.from_modeling_file(
                hf_modeling, model_dir, device="cuda")
            _to_cuda(self._model)
            n = _load_hf_bound(self._model, model_dir)
            self._h_cache = None
            _torch.cuda.synchronize()
            _log(f"instance H (HF-bound) up {time.time() - t0:.0f}s "
                 f"({n} tensors)")
        else:
            raise ValueError(f"INFINITORCH_M15_INSTANCE={self._instance!r} "
                             "not in {vllm, hf}")

        self.model_type = "qwen3"
        self.dtype = "bfloat16"
        self.eos_token_id = self.tok.eos_token_id
        _log(f"ShimInferEngine ready: instance={self._instance} "
             f"model={model_dir}")

    # ------------------------------------------------------------------ E1
    @staticmethod
    def _flat(x):
        if x is None:
            return None
        if hasattr(x, "to_numpy"):
            return x.to_numpy().reshape(-1).tolist()

        out = []
        stack = [x]
        while stack:
            item = stack.pop()
            if isinstance(item, (list, tuple)):
                stack.extend(reversed(item))
            else:
                out.append(item)
        return out

    def _reset_if_fresh(self, T, past):
        """Fresh sequence (prefill, incl. single-token prompt): reset."""
        if T > 1 or past == 0:
            if self._instance == "hf" and self._h_cache is not None:
                self._h_cache = None

    def forward(
        self,
        input_ids,
        position_ids=None,
        past_kv_lengths=None,
        total_kv_lengths=None,
        input_offsets=None,
        cu_seqlens=None,
        block_tables=None,
        slot_mapping=None,
        temperature=1.0,
        top_k=1,
        top_p=0.8,
        **_ignored,
    ):
        import torch as _torch

        ids = self._flat(input_ids)
        past_vals = self._flat(past_kv_lengths)
        past = int(past_vals[0]) if past_vals else 0
        T = len(ids)
        total = past + T

        if int(top_k or 1) > 1:
            raise NotImplementedError(
                "M15 seam is greedy-only (top_k<=1; the confirmed B5 "
                "passthrough)")
        offsets = self._flat(input_offsets)
        if offsets and len(offsets) > 2:
            raise RuntimeError(
                f"B={len(offsets) - 1} requested — the committed M15 regime "
                "is B=1 (fail-loud, no silent batching)")

        self._reset_if_fresh(T, past)

        if self._instance == "vllm":
            # engine-shaped virtual table (contiguous; the scheduler's
            # physical ids are bookkeeping-only — see the S2 note)
            bs = self._svc.block_size
            used = (total + bs - 1) // bs
            toks = [self._face.step(
                input_ids=_torch.tensor(ids, dtype=_torch.int64),
                position_ids=_torch.arange(past, total, dtype=_torch.int64),
                past_kv_lengths=_torch.tensor([past], dtype=_torch.int32),
                total_kv_lengths=_torch.tensor([total], dtype=_torch.int32),
                input_offsets=_torch.tensor([0, T], dtype=_torch.int32),
                cu_seqlens=_torch.tensor([0, T], dtype=_torch.int32),
                block_tables=_torch.tensor([list(range(used))],
                                           dtype=_torch.int32),
                slot_mapping=_torch.arange(past, total, dtype=_torch.int64),
            )]
        else:
            if self._h_cache is None:
                from infinitorch.hf.models.qwen3 import Qwen3Cache
                self._h_cache = Qwen3Cache()
            ids_t = _torch.tensor([ids], dtype=_torch.int64).cuda(_DEV)
            pos_t = _torch.arange(past, total, dtype=_torch.int64).cuda(_DEV)
            pos_t = pos_t.unsqueeze(0)
            out = self._model(ids_t, position_ids=pos_t,
                              past_key_values=self._h_cache, use_cache=True)
            toks = [int(out.logits.to_torch()[0, -1, :].argmax(-1))]

        _torch.cuda.synchronize()
        return _Ids(toks)
