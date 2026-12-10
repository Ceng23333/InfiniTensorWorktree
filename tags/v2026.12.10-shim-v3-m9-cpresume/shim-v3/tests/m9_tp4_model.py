# SPDX-License-Identifier: Apache-2.0
"""M9-TP4: eager tensor-parallel (TP=4) Qwen3-8B decoder over ctypes
libinfiniccl collectives (tests/m9ccl.py), single process, one thread per
device (vendor communication_group.cpp pattern; cards 4-7).

Sharding (Qwen3-8B: 36L, H=32, KV=8, HD=128, hidden=4096, inter=12288,
vocab=151936; per rank: 8 q heads, 2 kv heads):
  q/k/v/gate/up  column-parallel (weight dim0 sliced)
  o/down         row-parallel   (weight dim1 sliced, partial + AllReduce)
  embedding      replicated
  lm_head        vocab-parallel (dim0 sliced, partial logits + AllGather)
  norms, rope    replicated fp32 math

Forward is pure torch eager on bf16 weights (fp32 norm/softmax math), so
parity vs native HF is token-level with margins, not bitwise (documented).

KV cache: plain per-layer device tensors, eager append (no paged pool —
per the TP4 plan, paged wiring is a later stage).
"""
import math
import ctypes
import os

import torch
import torch.nn.functional as F

import m9ccl

DEV_BASE = 4
NR = 4
LIBIRT = ("/private/zenghua/worktrees-xstream-20261207/"
          "InfiniTensorWorktree-qwen3-235b/build/prefix/lib/libinfinirt.so")
SETDEV = ctypes.CDLL(LIBIRT)._ZN6infini2rt7runtime9SetDeviceEi
SETDEV.argtypes = [ctypes.c_int]
SETDEV.restype = ctypes.c_int


def rt_set_device(dev):
    rc = SETDEV(dev)
    if rc != 0:
        raise RuntimeError("infini::rt::runtime::SetDevice(%d) -> %d" % (dev, rc))


def _rms(x, w, eps):
    v = x.float().pow(2).mean(-1, keepdim=True)
    x = x.float() * torch.rsqrt(v + eps)
    return (x * w.float()).to(x.dtype if x.dtype != torch.float32 else w.dtype)


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class TP4Rank:
    """Per-rank model shard + eager decoder. One instance per device thread."""

    def __init__(self, rank=None, model_dir=None, ccl=None, comm=None,
                 max_tokens=512, cfg=None):
        from safetensors import safe_open
        import json as _jc
        # M9ParallelConfig path (Stage 3b): all TP decisions from the adapter
        if cfg is not None:
            rank = cfg.rank
            dev = cfg.devices[cfg.rank]
            NR_eff = cfg.tp_size
        else:
            NR_eff = NR
            dev = DEV_BASE + rank
        cfg_path = os.path.join(model_dir, "config.json")
        c = _jc.load(open(cfg_path))

        class _NS(dict):
            def __getattr__(self, k):
                return self[k]

        c = _NS(c)
        self.cfg_parallel = cfg
        self.nr = NR_eff
        self.rank = rank
        self.dev = dev
        self.torch_dev = torch.device("cuda", self.dev)
        self.ccl, self.comm = ccl, comm
        self.L = c.num_hidden_layers
        self.H, self.KV, self.HD = (c.num_attention_heads,
                                    c.num_key_value_heads, c.head_dim)
        self.hid, self.inter, self.V = (c.hidden_size, c.intermediate_size,
                                        c.vocab_size)
        self.eps = c.rms_norm_eps
        self.qh = self.H // NR_eff      # 8
        self.kvh = self.KV // NR_eff    # 2
        self.qd = self.qh * self.HD         # 1024
        self.kvd = self.kvh * self.HD       # 256
        self.id = self.inter // NR_eff          # 3072
        self.vd = self.V // NR_eff              # 37984
        self.q0, self.k0, self.i0, self.v0 = (
            rank * self.qd, rank * self.kvd, rank * self.id,
            rank * self.vd)
        self.max_tokens = max_tokens

        # rope tables (fp32), replicated
        inv = 1.0 / (c.rope_theta ** (
            torch.arange(0, self.HD, 2, dtype=torch.float32) / self.HD))
        pos = torch.arange(max_tokens * 4, dtype=torch.float32)
        emb = torch.cat((torch.outer(pos, inv), torch.outer(pos, inv)), -1)
        self.cos = emb.cos().to(self.torch_dev).to(torch.bfloat16)
        self.sin = emb.sin().to(self.torch_dev).to(torch.bfloat16)

        # ---- load per-rank weight shards ----
        torch.cuda.set_device(self.torch_dev)
        W = self._w = {}
        idx = {}
        import glob as _g
        import json as _j
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            idx = _j.load(open(idx_path))["weight_map"]
        else:
            f0 = _g.glob(os.path.join(model_dir, "*.safetensors"))[0]
            with safe_open(f0, framework="pt") as fh:
                idx = {k: f0 for k in fh.keys()}

        def get(name):
            with safe_open(os.path.join(model_dir, idx[name]),
                           framework="pt") as fh:
                return fh.get_tensor(name)

        def col(key, sl):     # column-parallel: slice dim0 (adapter slice
            # when a M9ParallelConfig is attached, else the rank-local math)
            t = get("model." + key)
            if cfg is not None:
                sl = None
                t = cfg.column_slice(t, dim=0, name=key)
            else:
                t = t[sl]
            W[key] = t.to(self.torch_dev, torch.bfloat16)

        def row(key, sl):     # row-parallel: slice dim1
            t = get("model." + key)
            if cfg is not None:
                t = cfg.row_slice(t, name=key)
            else:
                t = t[:, sl]
            W[key] = t.to(self.torch_dev, torch.bfloat16)

        def rep(key, dt=torch.bfloat16):  # replicated
            W[key] = get("model." + key).to(self.torch_dev, dt)

        def repf32(key):
            W[key] = get("model." + key).to(self.torch_dev, torch.float32)

        for li in range(self.L):
            p = f"layers.{li}."
            col(p + "self_attn.q_proj.weight", slice(self.q0, self.q0 + self.qd))
            col(p + "self_attn.k_proj.weight", slice(self.k0, self.k0 + self.kvd))
            col(p + "self_attn.v_proj.weight", slice(self.k0, self.k0 + self.kvd))
            row(p + "self_attn.o_proj.weight", slice(self.q0, self.q0 + self.qd))
            col(p + "mlp.gate_proj.weight", slice(self.i0, self.i0 + self.id))
            col(p + "mlp.up_proj.weight", slice(self.i0, self.i0 + self.id))
            row(p + "mlp.down_proj.weight", slice(self.i0, self.i0 + self.id))
            repf32(p + "input_layernorm.weight")
            repf32(p + "post_attention_layernorm.weight")
            repf32(p + "self_attn.q_norm.weight")
            repf32(p + "self_attn.k_norm.weight")
        repf32("norm.weight")
        rep("embed_tokens.weight")

        with safe_open(os.path.join(model_dir, idx["lm_head.weight"]),
                       framework="pt") as fh:
            lw = fh.get_tensor("lm_head.weight")
            if cfg is not None:
                lw = cfg.vocab_slice(lw)
            else:
                lw = lw[self.v0:self.v0 + self.vd]
            W["lm_head.weight"] = lw.to(self.torch_dev, torch.bfloat16)

        self.mem_gb = torch.cuda.memory_allocated(self.dev) / 2**30

    # ---- collectives (NULL stream: HCCL syncs internally per call) ----
    def _allreduce(self, t):
        rc = self.ccl.allreduce(t.data_ptr(), t.data_ptr(), t.numel(),
                                m9ccl.DT["bfloat16"], m9ccl.OP["sum"],
                                self.comm, None)
        if rc:
            raise RuntimeError("AllReduce: " + m9ccl.str_result(rc))
        return t

    def _allgather(self, t):
        out = torch.empty(self.nr * t.numel(), dtype=t.dtype, device=t.device)
        rc = self.ccl.allgather(t.data_ptr(), out.data_ptr(), t.numel(),
                                m9ccl.DT["bfloat16"], self.comm, None)
        if rc:
            raise RuntimeError("AllGather: " + m9ccl.str_result(rc))
        return out

    # ---- forward ----
    def _attn(self, li, x, pos_idx, kc, vc):
        W = self._w
        p = f"layers.{li}.self_attn."
        q = (x @ W[p + "q_proj.weight"].T).view(1, -1, self.qh, self.HD)
        k = (x @ W[p + "k_proj.weight"].T).view(1, -1, self.kvh, self.HD)
        v = (x @ W[p + "v_proj.weight"].T).view(1, -1, self.kvh, self.HD)
        # per-head QK RMSNorm (fp32 math, replicated weights)
        q = _rms(q, W[p + "q_norm.weight"], self.eps).to(torch.bfloat16)
        k = _rms(k, W[p + "k_norm.weight"], self.eps).to(torch.bfloat16)
        cos = self.cos[pos_idx].unsqueeze(1)   # (T,1,HD) bf16
        sin = self.sin[pos_idx].unsqueeze(1)
        q = (q * cos + _rotate_half(q) * sin).to(torch.bfloat16)
        k = (k * cos + _rotate_half(k) * sin).to(torch.bfloat16)
        kc.append(k); vc.append(v)
        K = torch.cat(kc, dim=1)               # (1,S,kvh,HD)
        V = torch.cat(vc, dim=1)
        S = K.shape[1]
        q = q.transpose(1, 2)                  # (1,qh,T,HD)
        K = K.repeat_interleave(self.qh // self.kvh, dim=2)  # heads dim
        V = V.repeat_interleave(self.qh // self.kvh, dim=2)
        K = K.transpose(1, 2)                  # (1,qh,S,HD)
        V = V.transpose(1, 2)
        sc = (q * (self.HD ** -0.5)).to(torch.bfloat16) @ K.transpose(-1, -2)
        sc = sc.float()
        T = q.shape[2]
        mask = torch.full((T, S), float("-inf"), device=sc.device)
        for t in range(T):
            mask[t, : S - T + t + 1] = 0.0
        probs = torch.softmax(sc + mask, -1).to(torch.bfloat16)
        o = (probs @ V).transpose(1, 2).reshape(1, -1, self.qd)
        return (o @ W[p + "o_proj.weight"].T)

    def forward(self, token_ids, caches):
        """token_ids: python list of new positions' token ids; appends to
        caches (per layer [kc, vc] lists). Returns full logits (1,V)."""
        h = self._w["embed_tokens.weight"][token_ids].unsqueeze(0).to(
            torch.bfloat16)
        T = len(token_ids)
        base = caches["len"]
        caches["len"] += T
        for li in range(self.L):
            W = self._w
            p = f"layers.{li}."
            x = _rms(h, W[p + "input_layernorm.weight"], self.eps).to(
                torch.bfloat16)
            pos = torch.arange(base, base + T, device=self.torch_dev)
            attn = self._attn(li, x, pos, caches[li][0], caches[li][1])
            h = h + self._allreduce(attn)
            x2 = _rms(h, W[p + "post_attention_layernorm.weight"],
                      self.eps).to(torch.bfloat16)
            g = x2 @ W[p + "mlp.gate_proj.weight"].T
            u = x2 @ W[p + "mlp.up_proj.weight"].T
            act = F.silu(g.float()).to(torch.bfloat16) * u
            down = act @ W[p + "mlp.down_proj.weight"].T
            h = h + self._allreduce(down)
        hn = _rms(h, W["norm.weight"], self.eps).to(torch.bfloat16)
        part = (hn @ W["lm_head.weight"].T).reshape(-1, self.vd)  # (T,vd)
        gathered = self._allgather(part)           # (NR*T*vd,)
        logits = gathered.view(self.nr, T, self.vd).permute(1, 0, 2).reshape(
            T, self.nr * self.vd)
        return logits

    def new_cache(self):
        c = {li: ([], []) for li in range(self.L)}
        c["len"] = 0
        return c
