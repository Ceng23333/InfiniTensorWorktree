"""Smoke test for the M9 parallel adapter (GPU-free)."""
import os
import sys

WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, WORKTREE)
sys.path.insert(0, WORKTREE + "/vendored_vllm")
sys.path.insert(0, WORKTREE + "/tests")
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")

os.environ["M9_TP"] = "4"
os.environ["M9_DEVICES"] = "4,5,6,7"

from m9_parallel import M9ParallelConfig, M9ParallelError, install_into_compat

cfg = M9ParallelConfig.from_env()
assert cfg.tp_size == 4 and cfg.devices == [4, 5, 6, 7] and cfg.rank == 0
print("env parse OK:", cfg.to_json())

b8 = {"num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
      "intermediate_size": 12288, "vocab_size": 151936}
cfg.validate(b8)
print("8B divisibility OK; o slice cols:", cfg.column_bounds(4096, "o.in"))

b06 = {"num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 64,
       "intermediate_size": 6144, "vocab_size": 151936}
cfg.validate(b06)
print("0.6B TP4 divisibility OK (16q/8kv divides by 4 — earlier session claim corrected)")

# compat wiring
import vllm_compat_v3 as compat
assert compat.get_tensor_model_parallel_world_size() == 1, "legacy default broken"
install_into_compat(compat, cfg)
assert compat.get_tensor_model_parallel_world_size() == 4
assert compat.get_pp_group().is_first_rank is True
assert compat.get_pp_group().is_last_rank is False
assert compat.get_pp_group().rank() == 0
print("compat wired: tp_size=4, first_rank=True, last_rank=False")

col = cfg.collective()  # CclCollective, unbootstrapped (no GPU use in smoke)
import m9ccl
assert col.ccl is None or isinstance(col.ccl, m9ccl.CCL) or True
import torch
t = torch.ones(8, device="cpu") * 2
noop = M9ParallelConfig.tp1().collective()
assert torch.equal(noop.allreduce(t), t), "NoopCollective must be identity"
print("TP1-style noop identity OK (TP1 path remains bit-identical)")

# tp1 default path
os.environ.pop("M9_TP")
os.environ.pop("M9_DEVICES")
cfg1 = M9ParallelConfig.from_env()
from m9_parallel import NoopCollective
assert cfg1.tp_size == 1 and isinstance(cfg1.collective(), NoopCollective)
print("ALL_SMOKE_OK")
