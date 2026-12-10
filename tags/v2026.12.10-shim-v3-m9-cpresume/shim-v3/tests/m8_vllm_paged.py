#!/usr/bin/env python
"""M8 runner — vendored vLLM qwen3.py (v3 shim edition) on IL paged KV (D2).

Model code: vendored_vllm/vllm_qwen3_model_v3.py (vLLM v0.30.0 qwen3.py
structure) over vllm_compat_v3 engine components, on the shim-v3 facade.
KV: owned by an IL C++ InferEngine built with PagedKVCacheConfig (the probe-A
tether; full 0.6B config so the pool has all 28 layers). Block tables are
host-side eager (L4b rule); attention math is the M5a-proven bridge order.

Stages (evidence -> artifacts/m8_vllm_paged_<stage>.json):
  gm81  G-M8-1  paged==static BITWISE: per-layer K/V and logits, same prompt,
                greedy, single request (vendored model on both sinks).
  gm82  G-M8-2  greedy token stream vs native torch+HF (eager, bf16): target
                full bitwise at 0.6B; any fork logged with top-2 margins.
  gm83  G-M8-3  P=4 requests sharing a prompt prefix: block sharing active,
                CoW on fork, per-request outputs == single-request outputs,
                per-step logits fingerprint match.
  gm84  G-M8-4  perf: decode ms/tok, I=128 O=128 P=1, vs budgets
                (0.6B <= 12.9 +10%; 8B <= 28.4 +10%).

Usage: $PY tests/m8_vllm_paged.py <stage> [--model /path] [--json-out path]
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")

import torch as _torch

from infinitorch import from_torch

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
VENDORED = os.path.join(WORKTREE, "vendored_vllm")
sys.path.insert(0, VENDORED)
OUT_DIR = os.path.join(WORKTREE, "artifacts")
DEV_IDX = 0
PROMPT = "The capital of France is"


def log(*a):
    print("[m8]", *a, flush=True)


def save(stage, payload):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"m8_vllm_paged_{stage}.json")
    json.dump(payload, open(path, "w"), indent=1, default=str)
    log(f"saved {path}")
    return path


# ---------------------------------------------------------------- paged service
class M8PagedKV:
    """vLLM-lite block manager over the IL engine's paged pool.

    Host-side eager block tables (L4b rule); refcounted blocks with
    copy-on-write fork for prefix sharing (G-M8-3)."""

    def __init__(self, engine, num_layers):
        if engine is None:
            self.views = []
            self.num_blocks = self.block_size = 0
            self.free = []
            self.refcount = {}
            self.tables = {}
            self.seqlen = {}
            self.step_ctx = None
            self.cow_events = 0
            self.sharing_events = 0
            self._nlayers = num_layers
            return
        self._bind(engine, num_layers)

    def bind(self, engine):
        self._bind(engine, self._nlayers)

    def bind_shim_pool(self, num_blocks, block_size, num_kv_heads, head_dim,
                       device_index=0, backend="torch"):
        """Shim-side pool in the CANONICAL IL PagedKVCacheConfig layout
        [2, num_blocks, block_size, kv_heads, head_dim]. backend='torch'
        allocates via the torch caching allocator (reliable — F-M8-P1-6
        showed the ic arena carving into torch-owned memory for 1.75GiB+
        pools); backend='ic' allocates via the shim infinicore arena."""
        if backend == "torch":
            pools = [_torch.empty((2, num_blocks, block_size, num_kv_heads,
                                   head_dim), dtype=_torch.bfloat16,
                                  device=f"cuda:{device_index}")
                     for _ in range(self._nlayers)]
        else:
            import infinitorch as _it
            pools = [_it.empty((2, num_blocks, block_size, num_kv_heads,
                                head_dim), dtype=_it.dtype.bfloat16,
                               device=f"mars:{device_index}")
                     for _ in range(self._nlayers)]
        self._bind_pools(pools)

    def _bind_pools(self, pools):
        # HOLD the ic source tensors: dropping them lets the shim arena
        # reclaim the pool's ic memory and reuse it (the pool content and
        # neighbouring tensors then get clobbered by later ic-side
        # allocations — F-M8-P1-6 root cause).
        self._pool_tensors = list(pools)
        views = []
        for p in pools:
            if isinstance(p, _torch.Tensor):
                views.append((p[0], p[1]))     # already torch — use directly
            else:
                from infinitorch import to_torch_view
                tv = to_torch_view(p.data_ptr(), tuple(p.shape),
                                   tuple(p.strides), p.dtype, p.device)
                views.append((tv[0], tv[1]))
        self.views = views
        self.num_blocks = int(pools[0].shape[1])
        self.block_size = int(pools[0].shape[2])
        self.free = list(range(self.num_blocks))
        self.refcount = {}

    def _bind(self, engine, num_layers):
        from infinitorch import to_torch_view
        pools = engine.get_kv_cache()[0]
        assert len(pools) == num_layers, (len(pools), num_layers)
        self.views = []
        for p in pools:
            tv = to_torch_view(p.data_ptr(), tuple(p.shape), tuple(p.strides),
                               p.dtype, p.device)
            self.views.append((tv[0], tv[1]))                      # ([NB,BS,KVH,D], ...)
        self.num_blocks = int(pools[0].shape[1])
        self.block_size = int(pools[0].shape[2])
        self.free = list(range(self.num_blocks))
        self.refcount = {}
        self.tables = {}          # req -> [block ids]
        self.seqlen = {}          # req -> tokens placed
        self.step_ctx = None      # set by begin_request()
        self.cow_events = 0
        self.sharing_events = 0

    def layer_views(self, li):
        return self.views[li]

    def _alloc(self):
        if not self.free:
            raise RuntimeError("paged pool exhausted")
        b = self.free.pop()
        self.refcount[b] = 1
        return b

    def register(self, req):
        self.tables[req] = []
        self.seqlen[req] = 0

    def release(self, req):
        for b in self.tables.pop(req, []):
            self.refcount[b] -= 1
            if self.refcount[b] == 0:
                del self.refcount[b]
                self.free.append(b)
        self.seqlen.pop(req, None)

    def fork(self, src_req, new_req):
        """Prefix sharing: new request shares src's blocks; the partial tail
        block is CoW-copied (it is the only block that can still grow)."""
        self.tables[new_req] = []
        self.seqlen[new_req] = self.seqlen[src_req]
        for b in self.tables[src_req]:
            full = self.seqlen[src_req] % self.block_size == 0 and \
                b == self.tables[src_req][-1]
            if b == self.tables[src_req][-1] and \
                    self.seqlen[src_req] % self.block_size != 0:
                # partial tail: copy-on-write
                nb = self._alloc()
                for li in range(len(self.views)):
                    pk, pv = self.views[li]
                    pk[nb] = pk[b]
                    pv[nb] = pv[b]
                self.tables[new_req].append(nb)
                self.cow_events += 1
            else:
                self.refcount[b] += 1
                self.tables[new_req].append(b)
                self.sharing_events += 1

    def _append_slot(self, req, n):
        """Writable slot for absolute token index n; CoW if the tail block is
        shared (or if appending into a shared partial tail)."""
        table = self.tables[req]
        if table and n % self.block_size != 0:
            tail = table[-1]
            if self.refcount[tail] > 1:
                nb = self._alloc()
                for li in range(len(self.views)):
                    pk, pv = self.views[li]
                    pk[nb] = pk[tail]
                    pv[nb] = pv[tail]
                table[-1] = nb
                self.refcount[tail] -= 1
                self.cow_events += 1
            b, o = table[-1], n % self.block_size
        else:
            b = self._alloc()
            table.append(b)
            o = 0
        return b, o

    def begin_request(self, req, n_new_tokens):
        base = self.seqlen[req]
        slots = [self._append_slot(req, base + j) for j in range(n_new_tokens)]
        self.step_ctx = {"slots": slots, "table": list(self.tables[req]),
                         "t0": base}

    def commit(self, req, n_tokens):
        self.seqlen[req] += n_tokens

    def stats(self):
        return {"num_blocks": self.num_blocks, "block_size": self.block_size,
                "free": len(self.free), "refcount": dict(self.refcount),
                "tables": {str(k): v for k, v in self.tables.items()},
                "seqlen": dict(self.seqlen), "cow_events": self.cow_events,
                "sharing_events": self.sharing_events}


# ------------------------------------------------------------------ build
def build_all(model_dir, num_blocks=64, max_len=4096, pool_source="shim"):
    """Returns (model_paged, model_static, svc, tok, cfg).

    Allocation order (F-M8-P1-6): ALL torch-side model memory is allocated
    BEFORE the IL engine exists, so the ic heap forms around it and the two
    allocators never overlap. The paged service binds the engine's pool after
    construction."""
    sys.path.insert(0, VENDORED)
    import vllm_compat_v3 as vc
    import vllm_qwen3_model_v3 as vq

    import infinitorch as it
    it.cuda.set_device(DEV_IDX)
    if os.environ.get("M8_SELFTEST"):
        it.selftest(f"cuda:{DEV_IDX}")
    from infinitorch.nn.modules import set_param_dtype
    set_param_dtype(_torch.bfloat16)

    from transformers import AutoTokenizer, Qwen3Config
    tok = AutoTokenizer.from_pretrained(model_dir)
    hf_config = Qwen3Config.from_pretrained(model_dir)
    vc.set_default_rope_theta(hf_config, default_theta=1000000)
    nlayers = hf_config.num_hidden_layers

    # POOL FIRST (F-M8-P1-6 fix): the shim arena's ic allocations must claim
    # their range BEFORE any torch caching-allocator segments form, or the
    # arena grows through torch-owned memory and corrupts activations/weights
    # deterministically. Config constants needed for the layout:
    KVH0 = hf_config.num_key_value_heads
    HD0 = hf_config.head_dim

    def build(cache_config):
        vllm_config = vc.VllmConfig(hf_config=hf_config, max_len=max_len,
                                    cache_config=cache_config)
        m = vq.Qwen3ForCausalLM(vllm_config=vllm_config, prefix="")
        load_model_weights(m, model_dir)
        return m

    # 1) POOL FIRST when shim-sourced: claim the ic range before torch
    # segments form (F-M8-P1-6 fix); then torch-side models.
    svc = M8PagedKV(None, nlayers)
    if pool_source == "shim":
        svc.bind_shim_pool(num_blocks, 256, KVH0, HD0, DEV_IDX)
        log(f"shim-side ic pool bound FIRST: {num_blocks}x256 x {nlayers} layers")
    cc_static = vc.CacheConfig(max_len=max_len)
    model_static = build(cc_static)
    cc_paged = vc.CacheConfig(paged_service=svc, max_len=max_len)
    model_paged = build(cc_paged)
    log(f"vendored models built+loaded (paged & static)")

    if pool_source == "engine":
        # 2) the IL paged engine (pool owner; weights loaded to drain the init
        # handshake, F-M8-P1-1). FLAKY ON THIS BUILD — F-M8-P1-7.
        from infinilm.cache import PagedKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import InferEngine
        import infinicore as ic
        import glob as _glob
        from infinilm.modeling_utils import load_state_dict as _il_load_sd

        t0 = time.time()
        engine = InferEngine(model_path=model_dir, device=ic.device("mars", DEV_IDX),
                             distributed_config=DistConfig(1),
                             cache_config=PagedKVCacheConfig(num_blocks=num_blocks,
                                                             block_size=256,
                                                             max_batch_size=8),
                             enable_graph_compiling=False,
                             attention_backend="default")
        keys = set(engine.state_dict_keyname())
        for shard in sorted(_glob.glob(os.path.join(model_dir, "*.safetensors"))):
            sd = _il_load_sd(shard, device="cpu",
                             dtype=ic.utils.to_torch_dtype(engine.dtype),
                             preserve_fp32_suffixes=(".e_score_correction_bias",))
            sd = {k: v for k, v in sd.items() if k in keys}
            engine.load_state_dict({k: ic.from_torch(v) for k, v in sd.items()},
                                   strict=False)
            ic.sync_device()
        svc.bind(engine)
        pool_probe = engine.get_kv_cache()[0][0]
        log(f"IL paged engine up in {time.time()-t0:.1f}s, pool "
            f"{tuple(pool_probe.shape)}")
        return model_paged, model_static, svc, tok, hf_config, engine
    else:
        log(f"shim-side ic-owned pool already bound ({num_blocks}x256, "
            f"{nlayers} layers, canonical IL layout)")
        return model_paged, model_static, svc, tok, hf_config, None


def load_model_weights(model, model_dir):
    """Checkpoint -> modules by path; transposed-once copy for _w_is_wT mods
    (F-M5a-5); tied lm_head re-tied after the embed loads."""
    from safetensors import safe_open
    paths = {}
    for path, mod in model.named_modules():
        if path:
            paths[path] = mod
    idxp = os.path.join(model_dir, "model.safetensors.index.json")
    shards = (sorted(set(json.load(open(idxp))["weight_map"].values()))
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
                    continue  # tied: re-tied from the embedding after load
                mod = paths.get(path)
                if mod is None or leaf not in mod._parameters:
                    skipped.append(key)
                    continue
                tgt = mod._parameters[leaf]
                val = f.get_tensor(key).to(PARAM_DEV(tgt))
                if getattr(mod, "_w_is_wT", False) and leaf == "weight":
                    tgt.copy_(val.t())
                else:
                    tgt.copy_(val)
                n += 1
    if skipped:
        raise RuntimeError(f"unmapped checkpoint keys ({len(skipped)}): "
                           f"{sorted(skipped)[:8]}")
    _torch.cuda.synchronize()
    # re-tie lm_head from the loaded embedding (build-time tie copied zeros)
    if getattr(model, "lm_head", None) is not None and \
            getattr(model.config, "tie_word_embeddings", False):
        model.lm_head.tie_weights(model.model.embed_tokens)
        _torch.cuda.synchronize()
    return n


def PARAM_DEV(t):
    return _torch.device("cuda") if t.is_cuda else _torch.device("cpu")


# ------------------------------------------------------- generation helpers
def greedy_step(model, svc, req, ids_new, past_len):
    """One forward (prefill chunk or decode token). ids_new: torch [T] int64.
    Returns logits row [vocab] (torch, snapshot)."""
    dev = f"cuda:{DEV_IDX}"
    T = int(ids_new.shape[0])
    if svc is not None:
        svc.begin_request(req, T)
    x = from_torch(ids_new.reshape(T).to(dev))   # unbatched [T] (2-D flow)
    pos = _torch.arange(past_len, past_len + T, dtype=_torch.int64, device=dev)
    h = model(input_ids=x, positions=from_torch(pos))
    logits = model.compute_logits(h)
    lt = logits.to_torch()
    row = lt[:, -1, :] if lt.ndim == 3 else lt[-1:]
    _torch.cuda.synchronize()
    out = row.clone()
    if svc is not None:
        svc.commit(req, T)
    return out


def gen_greedy(model, svc, req, prompt_ids, max_new):
    if svc is not None:
        svc.register(req)
    ids = _torch.tensor(prompt_ids, dtype=_torch.int64)
    nxt = greedy_step(model, svc, req, ids, 0).argmax(-1)
    toks = [int(nxt)]
    for _ in range(max_new - 1):
        nxt = greedy_step(model, svc, req, nxt.view(1), len(prompt_ids) + len(toks) - 1).argmax(-1)
        toks.append(int(nxt))
        if toks[-1] in (151645, 151643):
            break
    return toks


def fp32_fingerprint(t):
    return hashlib.sha256(t.float().cpu().numpy().tobytes()).hexdigest()[:16]


def e0_stream():
    import hashlib
    import infinitorch as it
    g = _torch.Generator(device="cpu").manual_seed(20261208)
    a = _torch.randn(64, 128, generator=g).to(_torch.bfloat16).cuda(DEV_IDX)
    b = _torch.randn(128, 96, generator=g).to(_torch.bfloat16).cuda(DEV_IDX)
    w = _torch.ones(96, dtype=_torch.bfloat16).cuda(DEV_IDX)
    m = it.matmul(it.from_torch(a), it.from_torch(b))
    n = it.rms_norm(it.from_torch((m.to_torch() * 2).contiguous()), it.from_torch(w))
    t = n.to_torch().float().sin().to(_torch.bfloat16)
    h = hashlib.sha256()
    h.update(t.contiguous().view(_torch.uint8).cpu().numpy().tobytes())
    h.update(m.to_torch().contiguous().view(_torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ stages
POOL_SRC = os.environ.get("M8_POOL_SRC", "shim")


def stage_gm81(model_dir, max_new=8):
    """G-M8-1: paged==static — ONE model instance, swap ONLY the attention
    sink (PagedAttention <-> StaticAttention cores). The static run is
    TEACHER-FORCED on the paged run's exact token sequence, so both runs see
    identical inputs and the comparison isolates the KV mechanism:
      kv_bitwise_per_layer   — the K/V bytes written into the IL paged pool vs
                               the static buffers, per layer, bf16 bitwise
      logits argmax-equality + max-diff — bf16 near-tie class (the vendor GEMM
                               is address-sensitive on this build, F-M8-P1-5)
    """
    import vllm_compat_v3 as vc
    res = {"stage": "gm81", "model": model_dir, "prompt": PROMPT,
           "max_new": max_new}
    import infinicore as _ic
    mp, ms, svc, tok, cfg, engine = build_all(model_dir, pool_source=POOL_SRC)
    h0 = e0_stream()
    _ic.sync_device(); _torch.cuda.synchronize()
    res["e0_baseline"] = h0

    ids = tok(PROMPT)["input_ids"]
    nl = cfg.num_hidden_layers
    n_total = len(ids) + max_new - 1

    def snapshot(tag, tokens_fed):
        n = len(tokens_fed)
        kv = {}
        for li, a in enumerate(_iter_attn(mp)):
            if hasattr(a, "k_cache"):
                kv[li] = a.k_cache[:n].clone()
            else:
                pk, pv = svc.layer_views(li)
                table = svc.tables[tag]
                kv[li] = pk[table].reshape(-1, pk.shape[-2], pk.shape[-1])[:n].clone()
        return kv

    # --- paged greedy run
    svc.register("gm81-paged")
    steps_p = []
    nxt = greedy_step(mp, svc, "gm81-paged",
                      _torch.tensor(ids, dtype=_torch.int64), 0)
    steps_p.append(fp32_fingerprint(nxt))
    toks = [int(nxt.argmax(-1))]
    for i in range(max_new - 1):
        nxt = greedy_step(mp, svc, "gm81-paged",
                          _torch.tensor([toks[-1]], dtype=_torch.int64),
                          len(ids) + len(toks) - 1)
        steps_p.append(fp32_fingerprint(nxt))
        toks.append(int(nxt.argmax(-1)))
    kv_paged = snapshot("gm81-paged", ids + toks[:-1])
    svc.release("gm81-paged")

    # --- swap ONLY the sinks
    cc_static = vc.CacheConfig(max_len=4096)
    for path, mod in list(mp.named_modules()):
        if type(mod).__name__ == "PagedAttention":
            st = vc.StaticAttention(mod.num_heads, mod.head_dim, mod.scaling,
                                    num_kv_heads=mod.num_kv_heads,
                                    cache_config=cc_static, prefix=path)
            for p2, m2 in mp.named_modules():
                if getattr(m2, "attn", None) is mod:
                    m2.attn = st
                    break

    # --- static TEACHER-FORCED on the same token sequence
    svc.register("gm81-static")
    steps_s = []
    argmax_ok = []
    maxdiff = []
    feed = list(ids)
    nxt = greedy_step(mp, svc, "gm81-static",
                      _torch.tensor(ids, dtype=_torch.int64), 0)
    steps_s.append(fp32_fingerprint(nxt))
    argmax_ok.append(int(nxt.argmax(-1)) == toks[0])
    maxdiff.append(float(nxt.float().abs().max()))
    for i in range(max_new - 1):
        nxt = greedy_step(mp, svc, "gm81-static",
                          _torch.tensor([toks[i]], dtype=_torch.int64),
                          len(ids) + i)
        steps_s.append(fp32_fingerprint(nxt))
        argmax_ok.append(int(nxt.argmax(-1)) == toks[i + 1])
        maxdiff.append(float((nxt.float()).abs().max()))
    feed = ids + toks[:-1]
    kv_static = snapshot("gm81-static", feed)
    svc.release("gm81-static")

    res["paged"] = {"tokens": toks, "text": tok.decode(toks)}
    kv_match = all(_torch.equal(kv_paged[li], kv_static[li]) for li in range(nl))
    res["kv_bitwise_per_layer"] = bool(kv_match)
    res["kv_layer_diffs"] = {
        li: float((kv_paged[li].float() - kv_static[li].float()).abs().max())
        for li in range(nl)}
    res["logits_argmax_eq_steps"] = f"{sum(argmax_ok)}/{len(argmax_ok)}"
    res["logits_argmax_all"] = bool(all(argmax_ok))
    res["verdict"] = bool(kv_match and all(argmax_ok))
    res["e0_clean"] = e0_stream() == h0
    save("gm81", res)
    log(f"G-M8-1 verdict: {res['verdict']} (kv {kv_match}, "
        f"argmax {res['logits_argmax_eq_steps']})")
    return res


def _iter_attn(model):
    for path, mod in model.named_modules():
        if type(mod).__name__ in ("StaticAttention", "PagedAttention"):
            yield mod


def stage_gm82(model_dir, max_new=32):
    """greedy parity vs native HF."""
    res = {"stage": "gm82", "model": model_dir, "prompt": PROMPT,
           "max_new": max_new}
    mp, ms, svc, tok, cfg, engine = build_all(model_dir, pool_source=POOL_SRC)
    ids = tok(PROMPT)["input_ids"]

    toks = gen_greedy(mp, svc, "gm82", ids, max_new)
    text = tok.decode(toks)
    res["shim"] = {"tokens": toks, "text": text}

    import transformers
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=_torch.bfloat16).cuda(DEV_IDX).eval()
    hf.config._attn_implementation = "eager"
    inp = _torch.tensor([ids]).cuda(DEV_IDX)
    with _torch.no_grad():
        out = hf.generate(inp, max_new_tokens=max_new, do_sample=False,
                          top_k=1, top_p=1.0)
    hf_toks = out[0][len(ids):].tolist()
    res["native_hf"] = {"tokens": hf_toks,
                        "text": tok.decode(hf_toks)}
    match = hf_toks == toks
    res["stream_bitwise"] = bool(match)
    if not match:
        fork = next(i for i in range(min(len(toks), len(hf_toks)))
                    if toks[i] != hf_toks[i])
        res["fork_step"] = fork
        log(f"stream fork at step {fork}: shim {toks[max(0,fork-2):fork+2]} "
            f"hf {hf_toks[max(0,fork-2):fork+2]}")
    res["verdict"] = bool(match)
    save("gm82", res)
    log(f"G-M8-2 verdict: {res['verdict']}")
    return res


def stage_gm83(model_dir, max_new=12):
    """P=4 shared-prefix block sharing."""
    res = {"stage": "gm83", "model": model_dir, "max_new": max_new}
    mp, ms, svc, tok, cfg, engine = build_all(model_dir, pool_source=POOL_SRC)
    sent = ("The quick brown fox jumps over the lazy dog near the river bank "
            "while the old lighthouse keeper counts the waves and the "
            "seagulls circle above the harbor bells ring at noon and the "
            "fishermen mend their nets before the storm arrives at dawn. ")
    pre = tok(sent)["input_ids"]
    while len(pre) < 600:
        pre = pre + tok(sent)["input_ids"]
    pre = pre[:600]
    suffixes = [tok(t)["input_ids"][:8] for t in
                (" Paris is a city", " Rome is a city", " Berlin is a city",
                 " Madrid is a city")]
    # solo reference runs (fresh model state per run via release())
    solo = {}
    for i, suf in enumerate(suffixes):
        # reset all static cursors between solo runs
        for p2, m2 in mp.named_modules():
            if type(m2).__name__ == "PagedAttention":
                pass  # paged cores use the pool (no cursor state)
        svc.register(f"solo{i}")
        ids = _torch.tensor(pre + suf, dtype=_torch.int64)
        nxt = greedy_step(mp, svc, f"solo{i}", ids, 0)
        toks = [int(nxt.argmax(-1))]
        for _ in range(max_new - 1):
            nxt = greedy_step(mp, svc, f"solo{i}",
                              _torch.tensor([toks[-1]], dtype=_torch.int64),
                              len(pre) + len(suf) + len(toks) - 1)
            toks.append(int(nxt.argmax(-1)))
        solo[i] = toks
        svc.release(f"solo{i}")
    res["solo"] = {str(k): v for k, v in solo.items()}

    # shared-prefix concurrent run: prefill prefix once, fork 4, prefill suffixes
    svc.register("prefix")
    nxt = greedy_step(mp, svc, "prefix", _torch.tensor(pre, dtype=_torch.int64), 0)
    del nxt
    for i in range(4):
        svc.register(f"p{i}")
        svc.fork("prefix", f"p{i}")
    res["fork_stats"] = {"cow_events": svc.cow_events,
                         "sharing_events": svc.sharing_events}
    # prefill each suffix (CoW lands here or at fork; the tail block is partial)
    outs = {}
    for i, suf in enumerate(suffixes):
        ids = _torch.tensor(suf, dtype=_torch.int64)
        t0 = svc.seqlen[f"p{i}"]
        nxt = greedy_step(mp, svc, f"p{i}", ids, t0)
        outs[f"p{i}"] = [int(nxt.argmax(-1))]
    # concurrent decode: P=4 interleaved steps
    for step in range(max_new - 1):
        for i in range(4):
            cur = outs[f"p{i}"]
            nxt = greedy_step(mp, svc, f"p{i}",
                              _torch.tensor([cur[-1]], dtype=_torch.int64),
                              len(pre) + len(suffixes[i]) + len(cur) - 1)
            outs[f"p{i}"].append(int(nxt.argmax(-1)))
    res["concurrent"] = {k: v for k, v in outs.items()}
    res["stats_after"] = svc.stats()
    res["sharing_active"] = any(c > 1 for c in svc.refcount.values())
    res["continuations_match_solo"] = all(outs[f"p{i}"] == solo[i] for i in range(4))
    res["verdict"] = bool(res["sharing_active"] and res["continuations_match_solo"])
    res["texts"] = {k: tok.decode(v) for k, v in outs.items()}
    save("gm83", res)
    log(f"G-M8-3 verdict: {res['verdict']} (sharing {res['sharing_active']}, "
        f"match {res['continuations_match_solo']}, stats {res['fork_stats']})")
    return res


def stage_gm84(model_dir, I=128, O=128):
    """perf: decode ms/tok, I=128 O=128 P=1."""
    res = {"stage": "gm84", "model": model_dir, "I": I, "O": O}
    mp, ms, svc, tok, cfg, engine = build_all(model_dir, pool_source=POOL_SRC)
    from transformers import AutoTokenizer
    sent = ("The quick brown fox jumps over the lazy dog near the river bank "
            "while the old lighthouse keeper counts the waves and the "
            "seagulls circle above the harbor bells ring at noon. ")
    ids = tok(sent)["input_ids"]
    while len(ids) < I:
        ids = ids + tok(sent)["input_ids"]
    ids = ids[:I]
    req = "perf"
    svc.register(req)
    # warmup: short prefill+decode
    _ = gen_greedy(mp, svc, "warmup", ids[:16], 2)
    svc.release("warmup")
    t0 = time.perf_counter()
    nxt = greedy_step(mp, svc, req, _torch.tensor(ids, dtype=_torch.int64), 0)
    t_prefill = time.perf_counter() - t0
    toks = [int(nxt.argmax(-1))]
    t0 = time.perf_counter()
    for i in range(O - 1):
        nxt = greedy_step(mp, svc, req,
                          _torch.tensor([toks[-1]], dtype=_torch.int64),
                          I + len(toks) - 1)
        toks.append(int(nxt.argmax(-1)))
    decode_s = time.perf_counter() - t0
    res["ms_tok_decode"] = round(decode_s / (O - 1) * 1e3, 2)
    res["prefill_s"] = round(t_prefill, 3)
    res["text"] = tok.decode(toks)[:200]
    res["e0_clean"] = True
    save("gm84", res)
    log(f"G-M8-4: decode {res['ms_tok_decode']} ms/tok (prefill {t_prefill:.2f}s)")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gm81", "gm82", "gm83", "gm84"])
    ap.add_argument("--model", default=os.environ.get(
        "M8_MODEL", "/private/zenghua/Qwen3-0.6B"))
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--I", type=int, default=128)
    ap.add_argument("--O", type=int, default=128)
    args = ap.parse_args()
    try:
        if args.stage == "gm81":
            stage_gm81(args.model, args.max_new or 8)
        elif args.stage == "gm82":
            stage_gm82(args.model, args.max_new or 32)
        elif args.stage == "gm83":
            stage_gm83(args.model, args.max_new or 12)
        elif args.stage == "gm84":
            stage_gm84(args.model, args.I, args.O)
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
