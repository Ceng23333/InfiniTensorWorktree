"""M9 parallel-config adapter — the single owner of TP decisions for the
vendored shim model stack (PLAN-FLASHATTN addendum to M9; Stage 3b seam).

Owns: world/rank/devices, mode, capture granularity, collective backend
binding, cache/pool passthrough, divisibility validation, shard slicing.
Consumers: vllm_compat_v3 stubs, m9_tp4_model / m9_tp4_captured /
m9_tp4_subprocess, runners.

Design rules:
- Default (no env) = TP1, bit-identical to the frozen legacy behavior.
- Fail fast at build time on divisibility (0.6B @ TP4 must not reach a GPU).
- One collective seam: `collective()` returns a backend object; swap ctypes
  m9ccl -> infinicore.op.distributed later without touching model code.
"""
import ctypes
import json
import os


class M9ParallelError(ValueError):
    pass


class M9ParallelConfig:
    """Rank-local view of the TP decision set. Construct via from_env() in
    each process (rank worker or driver); tp1() for legacy paths."""

    def __init__(self, tp_size=1, rank=0, devices=None, mode="threads",
                 gran="full", backend="ctypes-ccl", num_blocks=64,
                 block_size=256, pool_source="shim", uid_file=None,
                 barrier_dir=None, model_dir=None, dtype="bf16"):
        self.tp_size = int(tp_size)
        self.rank = int(rank)
        self.devices = list(devices) if devices else [0]
        if len(self.devices) != self.tp_size:
            raise M9ParallelError(
                f"devices {self.devices} != tp_size {self.tp_size}")
        if not (0 <= self.rank < self.tp_size):
            raise M9ParallelError(f"rank {self.rank} out of range")
        self.mode = mode                # "threads" | "subprocess"
        self.gran = gran                # "full" | "mlp" | "tail"
        self.backend = backend          # "ctypes-ccl" | "ic-ops" (future)
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        if self.block_size % 256 != 0:
            raise M9ParallelError("block_size % 256 != 0 (F-M8-P1-2)")
        self.pool_source = pool_source
        self.uid_file = uid_file        # subprocess bootstrap: uniqueId blob
        self.barrier_dir = barrier_dir  # subprocess lockstep: file barriers
        self.model_dir = model_dir
        self.dtype = dtype

    # ------------------------------------------------------------ factories
    @classmethod
    def tp1(cls, device=0, **kw):
        return cls(tp_size=1, rank=0, devices=[int(device)], **kw)

    @classmethod
    def from_env(cls, hf_config=None, **over):
        """Read the decision set from the environment. hf_config (dict) enables
        divisibility validation when provided."""
        tp = int(os.environ.get("M9_TP", "1"))
        devs = [int(x) for x in
                os.environ.get("M9_DEVICES", "0").split(",") if x != ""]
        if len(devs) == 1 and tp > 1:
            devs = list(range(devs[0], devs[0] + tp))
        rank = int(os.environ.get("M9_RANK", "0"))
        kw = dict(
            mode=os.environ.get("M9_MODE", "threads"),
            gran=os.environ.get("M9_GRAN", "full"),
            backend=os.environ.get("M9_CCL", "ctypes-ccl"),
            num_blocks=int(os.environ.get("M9_POOL_BLOCKS", "64")),
            block_size=int(os.environ.get("M9_POOL_BLOCK_SIZE", "256")),
            uid_file=os.environ.get("M9_UID_FILE"),
            barrier_dir=os.environ.get("M9_BARRIER_DIR"),
            model_dir=os.environ.get("MODEL_DIR"),
        )
        kw.update(over)
        cfg = cls(tp_size=tp, rank=rank, devices=devs, **kw)
        if hf_config is not None:
            cfg.validate(hf_config)
        return cfg

    # ------------------------------------------------------------ validation
    def validate(self, hf_config):
        """Fail fast on TP divisibility. hf_config = HF config.json dict."""
        def need(dividend, divisor, what):
            if dividend % divisor != 0:
                raise M9ParallelError(
                    f"TP{self.tp_size}: {what}={dividend} not divisible "
                    f"(per-rank would be fractional). "
                    f"Refusing to build — see notes/P5-TP4-FEASIBILITY.md "
                    f"(0.6B 16q/8kv is the documented TP4-incompatible shape).")
        h = int(hf_config.get("num_attention_heads", 0))
        kv = int(hf_config.get("num_key_value_heads", 0))
        hd = int(hf_config.get("head_dim") or 0)
        inter = int(hf_config.get("intermediate_size", 0))
        vocab = int(hf_config.get("vocab_size", 0))
        need(h, self.tp_size, "num_attention_heads")
        need(kv, self.tp_size, "num_key_value_heads")
        if kv and h % kv != 0:
            raise M9ParallelError(f"GQA ratio h%kv != 0 ({h}%{kv})")
        if hd and (hd > 256 or hd % 8 != 0):
            raise M9ParallelError(f"head_dim {hd} outside provider support")
        need(inter, self.tp_size, "intermediate_size")
        need(vocab, self.tp_size, "vocab_size")
        return True

    # ------------------------------------------------------------ sharding
    def column_bounds(self, total, name="dim"):
        """Contiguous even split for column-parallel weights; asserts divisibility
        (vLLM pads some dims — we refuse instead, per validate())."""
        if total % self.tp_size != 0:
            raise M9ParallelError(f"{name}={total} not divisible by TP")
        per = total // self.tp_size
        return self.rank * per, (self.rank + 1) * per

    def column_slice(self, weight, dim=0, name="weight"):
        a, b = self.column_bounds(weight.shape[dim], name)
        sl = [slice(None)] * weight.dim()
        sl[dim] = slice(a, b)
        return weight[tuple(sl)].contiguous()

    def row_slice(self, weight, name="weight"):
        """Row-parallel: shard input dim (dim 1 for (out,in) weights)."""
        return self.column_slice(weight, dim=1, name=name)

    def vocab_slice(self, weight, name="lm_head"):
        return self.column_slice(weight, dim=0, name=name)

    # ------------------------------------------------------------ collectives
    def collective(self):
        """Backend seam. TP1 -> NoopCollective (bit-identical legacy path).
        TP>1 -> CclCollective over tests/m9ccl.py (ctypes libinfiniccl); the
        runner drives bootstrap() then per-step allreduce/allgather. Ticket
        Ask 2 swaps this for infinicore.op.distributed without model changes."""
        if self.tp_size == 1:
            return NoopCollective(self)
        if self.backend == "ctypes-ccl":
            import sys
            here = os.path.dirname(os.path.abspath(__file__))
            for cand in (os.path.join(os.path.dirname(here), "tests"), here):
                if os.path.isdir(cand) and cand not in sys.path:
                    sys.path.insert(0, cand)
            return CclCollective(self)
        if self.backend == "guest-pybind":
            import sys
            here = os.path.dirname(os.path.abspath(__file__))
            for cand in (os.path.join(here, "lib"),
                         os.path.join(os.path.dirname(here), "tests"), here):
                if os.path.isdir(cand) and cand not in sys.path:
                    sys.path.insert(0, cand)
            return GuestCollective(self)
        raise M9ParallelError(f"unknown collective backend {self.backend}")

    # ------------------------------------------------------------ compat seam
    def compat_view(self):
        """Values the vllm_compat_v3 stubs should expose to the vendored model."""
        return {
            "tp_size": self.tp_size,
            "rank": self.rank,
            "is_first_rank": self.rank == 0,
            "is_last_rank": self.rank == self.tp_size - 1,
        }

    def to_json(self):
        return json.dumps(self.__dict__, sort_keys=True)



class GuestCollective:
    """TP>1 backend over the guest pybind module _m9dist
    (infinicore::op::distributed + infiniccl comm init in C++; capture-safe
    ops, no DT/OP hand-tables, no mangled symbols). Same surface as
    CclCollective. F-M9-18: infinicore current-device state is process-global
    — device-select + op-launch are serialized under one lock; kernels stay
    async on per-device streams. F-M9-16: HCCL cross-process bootstrap needs
    HCCL_SOCKET_IFNAME=<interface name> (eth0) in the env."""

    _lock = None

    def __init__(self, cfg, comm=None, ccl=None, sync_fn=None):
        self.cfg = cfg
        self.comm = comm
        self.sync_fn = sync_fn
        self._m9 = None
        if GuestCollective._lock is None:
            import threading
            GuestCollective._lock = threading.Lock()

    def _mod(self):
        if self._m9 is None:
            import sys
            here = os.path.dirname(os.path.abspath(__file__))
            for cand in (os.path.join(here, "lib"), here):
                if os.path.isdir(cand) and cand not in sys.path:
                    sys.path.insert(0, cand)
            self._m9 = __import__("_m9dist")
        return self._m9

    def _ic(self, dev, fn):
        with GuestCollective._lock:
            self._mod().warm_device(int(dev))
            return fn()

    # ------------------------------------------------------------ bootstrap
    def bootstrap_subprocess(self):
        """Rank0: create uid, write M9_UID_FILE (fsync). All ranks: read,
        C++ setDevice + CommInitRank via _m9dist."""
        m9 = self._mod()
        dev = int(self.cfg.devices[self.cfg.rank])
        if not self.cfg.uid_file:
            raise M9ParallelError("subprocess bootstrap needs M9_UID_FILE")
        if self.cfg.rank == 0:
            uid = m9.get_unique_id(dev)
            with open(self.cfg.uid_file, "wb") as f:
                f.write(uid)
                f.flush()
                os.fsync(f.fileno())
        else:
            t0 = os.path.time() if hasattr(os.path, "time") else None
            import time
            t0 = time.time()
            while not os.path.exists(self.cfg.uid_file):
                if time.time() - t0 > 180:
                    raise M9ParallelError("timeout waiting for uid file")
                time.sleep(0.02)
        self.comm = m9.comm_init_rank(self.cfg.tp_size, m9.get_unique_id.__self__ if False else
                                      open(self.cfg.uid_file, "rb").read(),
                                      self.cfg.rank, dev)
        self.dev = dev

    def bootstrap_threads(self, comm):
        self.comm = comm
        self.dev = int(self.cfg.devices[self.cfg.rank])

    # ------------------------------------------------------------ tensor ops
    def _dt(self, t):
        key = str(t.dtype).split(".")[-1]
        m = {"bfloat16": "bfloat16", "float16": "float16",
             "float32": "float32", "int32": "int32", "int64": "int64"}
        if key not in m:
            raise M9ParallelError(f"unsupported collective dtype {t.dtype}")
        return m[key]

    def allreduce(self, t, op="sum"):
        self._ic(self.dev, lambda: self._mod().allreduce_into(
            t.data_ptr(), t.data_ptr(), list(t.shape), self._dt(t),
            self.comm, op, self.dev))
        if self.sync_fn:
            self.sync_fn()
        return t

    def allgather(self, t, world=None):
        world = world or self.cfg.tp_size
        import torch
        out = torch.empty((world * t.numel(),), dtype=t.dtype,
                          device=t.device)
        self._ic(self.dev, lambda: self._mod().allgather_into(
            out.data_ptr(), t.data_ptr(), list(t.shape), self._dt(t),
            self.comm, self.dev))
        if self.sync_fn:
            self.sync_fn()
        return out

    def reduce_scatter(self, t, op="sum"):
        import torch
        out = torch.empty((t.numel() // self.cfg.tp_size,), dtype=t.dtype,
                          device=t.device)
        self._ic(self.dev, lambda: self._mod().reduce_scatter_into(
            out.data_ptr(), t.data_ptr(), list(t.shape),
            list(out.shape()), self._dt(t), self.comm, op, self.dev))
        if self.sync_fn:
            self.sync_fn()
        return out

    def broadcast(self, t, root=0):
        raise M9ParallelError("broadcast not supported on Mars/HCCL backend")



class NoopCollective:
    """TP1 backend — every op is the identity, matching legacy behavior."""

    def __init__(self, cfg):
        self.cfg = cfg

    def allreduce(self, t, op="sum"):
        return t

    def allgather(self, t, world=None):
        return t

    def reduce_scatter(self, t, op="sum"):
        return t

    def broadcast(self, t, root=0):
        return t


class CclCollective:
    """TP>1 backend over m9ccl.CCL (ctypes libinfiniccl). Rank-local: call
    bootstrap() once (runner-provided comm handles or file uid), then the
    tensor-level ops. Tensors must live on the rank device; sync is the
    caller's duty (F-M8-P1-8 — ic streams are not torch-ordered)."""

    def __init__(self, cfg, comm=None, ccl=None, sync_fn=None):
        self.cfg = cfg
        self.comm = comm          # infinicclComm_t handle for THIS rank
        self.ccl = ccl            # m9ccl.CCL instance (lib loaded)
        self.sync_fn = sync_fn    # callable() — ic/torch sync for this rank

    # ------------------------------------------------------------- bootstrap
    def bootstrap_threads(self, comm):
        """Threads mode: the runner owns the 4 threads + SetDevice discipline
        (F-M9-10) and hands this rank its comm handle."""
        self.comm = comm

    def bootstrap_subprocess(self):
        """Subprocess mode: read the uid blob written by rank 0, SetDevice
        this rank's card, CommInitRank. Uses m9ccl directly."""
        if not self.cfg.uid_file:
            raise M9ParallelError("subprocess bootstrap needs M9_UID_FILE")
        from m9ccl import CCL, UNIQUE_ID_BYTES, UniqueId
        self.ccl = self.ccl or CCL()
        uid = UniqueId()
        with open(self.cfg.uid_file, "rb") as f:
            blob = f.read()
        ctypes.memmove(uid.internal, blob, min(len(blob), UNIQUE_ID_BYTES))
        self._set_device(self.cfg.devices[self.cfg.rank])
        comm, rc = self.ccl.comm_init_rank(self.cfg.tp_size, uid,
                                           self.cfg.rank)
        # F-M9-16: m9ccl.comm_init_rank returns (comm, rc) — surface rc
        # (cross-process bootstrap needs HCCL_SOCKET_IFNAME=<iface-name>,
        # e.g. eth0; IP or hostname values fail with rc=2 / 0.0.0.0 connect)
        if rc != 0:
            from m9ccl import str_result
            raise M9ParallelError("CommInitRank: " + str_result(rc))
        self.comm = comm

    @staticmethod
    def _set_device(dev):
        """F-M9-10: infini::rt::runtime::SetDevice BEFORE CommInitRank."""
        import ctypes
        rt = ctypes.CDLL("libinfinirt.so")
        fn = getattr(rt, "_ZN6infini2rt7runtime9SetDeviceEi")
        fn.restype = None
        fn.argtypes = [ctypes.c_int]
        fn(int(dev))

    # ------------------------------------------------------------- tensor ops
    @staticmethod
    def _dt(t):
        name = {16: "half", "torch.float16": "half"}.get(
            getattr(t, "dtype", None) and t.dtype, None)
        m = {"bfloat16": "bfloat16", "float16": "half", "float32": "float32",
             "int32": "int32", "int64": "int64"}
        key = str(t.dtype).split(".")[-1]
        if key not in m:
            raise M9ParallelError(f"unsupported collective dtype {t.dtype}")
        return m[key]

    def allreduce(self, t, op="sum"):
        from m9ccl import DT, OP
        rc = self.ccl.allreduce(t.data_ptr(), t.data_ptr(), t.numel(),
                                DT[self._dt(t)], OP[op], self.comm)
        if rc != 0:
            raise M9ParallelError(f"allreduce rc={rc}")
        if self.sync_fn:
            self.sync_fn()
        return t

    def allgather(self, t, world=None):
        """Concatenate world copies of t along dim 0 -> new tensor."""
        from m9ccl import DT
        world = world or self.cfg.tp_size
        n = t.numel()
        out = _torch_empty((world * n,), dtype=t.dtype, device=t.device)
        rc = self.ccl.allgather(t.data_ptr(), out.data_ptr(), n,
                                DT[self._dt(t)], self.comm)
        if rc != 0:
            raise M9ParallelError(f"allgather rc={rc}")
        if self.sync_fn:
            self.sync_fn()
        return out

    def reduce_scatter(self, t, op="sum"):
        from m9ccl import DT, OP
        n = t.numel()
        out = _torch_empty((n // self.cfg.tp_size,), dtype=t.dtype,
                           device=t.device)
        rc = self.ccl.reducescatter(t.data_ptr(), out.data_ptr(),
                                    out.numel(), DT[self._dt(t)], OP[op],
                                    self.comm)
        if rc != 0:
            raise M9ParallelError(f"reduce_scatter rc={rc}")
        if self.sync_fn:
            self.sync_fn()
        return out


def _torch_empty(shape, dtype, device):
    import torch
    return torch.empty(shape, dtype=dtype, device=device)


def install_into_compat(compat_module, cfg):
    """Point the vllm_compat_v3 stubs at a rank-local cfg. Call AFTER importing
    compat but BEFORE building the model (the model reads tp_size at import of
    the model module — pass cfg values via compat.get_tensor_model_parallel_world_size).
    Legacy note: when cfg is None the stubs keep their frozen literals."""
    compat_module.M9_PARALLEL = cfg
    if cfg is None:
        return
    view = cfg.compat_view()
    compat_module.get_tensor_model_parallel_world_size = (lambda v=view["tp_size"]: v)
    grp = type("_M9Group", (), {})()
    grp.rank = lambda r=view["rank"]: r
    grp.is_first_rank = view["is_first_rank"]
    grp.is_last_rank = view["is_last_rank"]
    compat_module._PP = grp
    if hasattr(compat_module, "get_tensor_model_parallel_rank"):
        compat_module.get_tensor_model_parallel_rank = grp.rank
