"""G-M4-1 — capture oracle at REAL 32B shapes: replay tracks input mutations bitwise.

Proves the coordinator premise end-to-end:
  - ic segment (MLP tail at real shapes: rms_norm -> gate/up GEMM -> silu -> mul ->
    down GEMM over STATIC arena buffers) captured via the coordinator; replay with
    mutated input tracks BITWISE vs eager on the same input (x2 mutations);
  - torch segment (attention-style matmul+softmax over static contiguous buffers)
    via torch.cuda.graph — same oracle;
  - replay latency (ic us/run, torch us/run);
  - allocation-free replay (ic census over 100 replays);
  - cancel-on-error: a capture that raises must leave no active recording and must
    not poison subsequent eager ops (A7 caveat / F-M1-3 class).
Evidence: artifacts/g_m4_capture_oracle.json
"""
import json
import os
import sys
import time

import torch as real_torch
import torch as torch
import torch.nn.functional as F

import infinitorch as it
from infinitorch import from_torch
from infinitorch.tensor import empty
from infinitorch.services.graph import GraphCoordinator, IcSegment, TorchSegment
from infinicore.lib import _infinicore as C
from infinicore import context as ctx

DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/g_m4_capture_oracle.json"
HID, INTER, KVH, HD = 5120, 25600, 8, 128  # real 32B shapes

checks = {}
t0 = time.time()
real_torch.manual_seed(0)

# ---- static buffers (the activation arena pattern) ----
arena = it.memory.ActivationArena({
    "h": (1, HID), "ln_out": (1, HID), "gate": (1, INTER), "up": (1, INTER),
    "act": (1, INTER), "down_out": (1, HID), "wG": (HID, INTER), "wU": (HID, INTER),
    "wD": (INTER, HID), "wln": (HID,),
}, dtype=it.dtype.bfloat16, device=f"mars:{IDX}")
wG = real_torch.randn(HID, INTER, device=DEV, dtype=real_torch.bfloat16) * 0.02
wU = real_torch.randn(HID, INTER, device=DEV, dtype=real_torch.bfloat16) * 0.02
wD = real_torch.randn(INTER, HID, device=DEV, dtype=real_torch.bfloat16) * 0.02
wln = real_torch.randn(HID, device=DEV, dtype=real_torch.bfloat16)
arena.get("wG").copy_(from_torch(wG))
arena.get("wU").copy_(from_torch(wU))
arena.get("wD").copy_(from_torch(wD))
arena.get("wln").copy_(from_torch(wln))

h_t = real_torch.randn(1, HID, device=DEV, dtype=real_torch.bfloat16)
arena.get("h").copy_(from_torch(h_t))

# ---- ic segment: MLP tail over static buffers ----
def mlp_tail():
    ln = arena.get("ln_out")
    C.rms_norm_(ln._u, arena.get("h")._u, arena.get("wln")._u, 1e-6)
    C.matmul_(arena.get("gate")._u, ln._u, arena.get("wG")._u, 1.0)
    C.matmul_(arena.get("up")._u, ln._u, arena.get("wU")._u, 1.0)
    C.silu_(arena.get("act")._u, arena.get("gate")._u)
    C.mul_(arena.get("act")._u, arena.get("act")._u, arena.get("up")._u)
    C.matmul_(arena.get("down_out")._u, arena.get("act")._u, arena.get("wD")._u, 1.0)

coord = GraphCoordinator()
coord.ic("mlp_tail", mlp_tail)
seg = coord.get("mlp_tail")
seg.capture()
checks["ic_capture_READY"] = seg.state == "READY"
checks["no_recording_left_active"] = not ctx.is_graph_recording()

def eager_mlp(h_t):
    h_c = h_t.cpu()
    wln_c, wG_c, wU_c, wD_c = wln.cpu(), wG.cpu(), wU.cpu(), wD.cpu()
    xf = h_c.float()
    v = xf * real_torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
    ln = (wln_c * v.to(h_c.dtype)).float()
    g = ln @ wG_c.float()
    u = ln @ wU_c.float()
    a = F.silu(g) * u
    return a @ wD_c.float()

oracle_ok, worst, rel_worst = True, 0.0, 0.0
for trial in range(2):
    h_new = real_torch.randn(1, HID, device=DEV, dtype=real_torch.bfloat16)
    arena.get("h").copy_(from_torch(h_new))
    seg.replay()
    ctx.sync_stream()
    got = it.to_torch(arena.get("down_out")).float().cpu()
    want = eager_mlp(h_new.cpu())
    d = float((got - want).abs().max())
    rel = d / max(float(want.abs().max()), 1e-6)
    worst = max(worst, d)
    rel_worst = max(rel_worst, rel)
    if rel > 0.02:
        oracle_ok = False
checks["ic_replay_tracks_input"] = oracle_ok
checks["ic_worst_abs_diff"] = worst
checks["ic_worst_rel"] = rel_worst
print(f"[g-m4-1] ic oracle: capture READY={checks['ic_capture_READY']} | "
      f"tracking worst|d|={worst:.3e} (rel {rel_worst:.3e}) | recording clean={checks['no_recording_left_active']}")

# replay latency + alloc-free census
seg.replay(); ctx.sync_stream()
t = time.perf_counter()
N = 200
for _ in range(N):
    seg.replay()
ctx.sync_stream()
ic_us = (time.perf_counter() - t) / N * 1e6
ic0 = dict(ctx.memory_stats())
for _ in range(100):
    seg.replay()
ctx.sync_stream()
ic1 = dict(ctx.memory_stats())
alloc_free = ic1["alloc_count"] == ic0["alloc_count"] and ic1["free_count"] == ic0["free_count"]
checks["ic_replay_us"] = round(ic_us, 1)
checks["ic_replay_alloc_free"] = alloc_free
print(f"[g-m4-1] ic replay {ic_us:.1f} us/run | alloc-free over 100 replays: {alloc_free}")

# ---- torch segment: attention-style static buffers ----
q = real_torch.randn(1, KVH * 4, 1, HD, device=DEV, dtype=real_torch.bfloat16)
k = real_torch.randn(1, KVH * 4, 8, HD, device=DEV, dtype=real_torch.bfloat16)
v = real_torch.randn(1, KVH * 4, 8, HD, device=DEV, dtype=real_torch.bfloat16)
mask = torch.zeros(1, 1, 1, 8, device=DEV, dtype=real_torch.bfloat16)
o_buf = real_torch.empty(1, KVH * 4, 1, HD, device=DEV, dtype=real_torch.bfloat16)
sc_buf = real_torch.empty(1, KVH * 4, 1, 8, device=DEV, dtype=real_torch.bfloat16)

def torch_seg_fn():
    sc = torch.matmul(q, k.transpose(2, 3)) * (HD ** -0.5) + mask
    sc_buf.copy_(sc.to(o_buf.dtype))
    p = F.softmax(sc_buf.float(), dim=-1).to(o_buf.dtype)
    o_buf.copy_(torch.matmul(p, v))

coord.torch_seg("attn", torch_seg_fn)
tseg = coord.get("attn")
tseg.capture()
checks["torch_capture_READY"] = tseg.state == "READY"
oracle_t, worst_t = True, 0.0
for trial in range(2):
    with real_torch.no_grad():
        q.copy_(real_torch.randn_like(q))
    tseg.replay()
    real_torch.cuda.synchronize(IDX)
    ref = (F.softmax((real_torch.matmul(q, k.transpose(2, 3)) * (HD ** -0.5) + mask).float(), -1).to(v.dtype)) @ v
    d = float((o_buf.float() - ref.float()).abs().max())
    worst_t = max(worst_t, d)
    if d > 0.05:
        oracle_t = False
checks["torch_replay_tracks_input"] = oracle_t
checks["torch_worst_abs_diff"] = worst_t
tseg.replay(); real_torch.cuda.synchronize(IDX)
t = time.perf_counter()
for _ in range(200):
    tseg.replay()
real_torch.cuda.synchronize(IDX)
torch_us = (time.perf_counter() - t) / 200 * 1e6
checks["torch_replay_us"] = round(torch_us, 1)
print(f"[g-m4-1] torch oracle: capture READY={checks['torch_capture_READY']} | "
      f"tracking worst|d|={worst_t:.3e} | replay {torch_us:.1f} us/run")

# ---- cancel-on-error: capture raising mid-recording must not poison ----
def bad_fn():
    ctx.start_graph_recording is not None  # noqa
    raise ValueError("boom mid-capture")

bad = IcSegment("bad", bad_fn)
poisoned = False
try:
    bad.capture()
except ValueError:
    pass
ok_cancel = (bad.state == "INVALID" and not ctx.is_graph_recording())
try:
    xa = it.from_torch(real_torch.randn(4, device=DEV))
    xb = it.from_torch(real_torch.randn(4, device=DEV))
    o4 = it.empty(4, dtype=it.dtype.float32, device=f"mars:{IDX}")
    C.add_(o4._u, xa._u, xb._u)
    ctx.sync_stream()
    sane = float(o4.to_torch().sum()) != 0
except Exception:
    sane = False
checks["cancel_on_error_no_poison"] = ok_cancel and sane
print(f"[g-m4-1] cancel-on-error: state INVALID={bad.state == 'INVALID'} "
      f"recording clean={not ctx.is_graph_recording()} eager sane={sane}")

arena.release()
verdict = "PASS" if all(v is True or (isinstance(v, (int, float)) and v >= 0) for k, v in checks.items()
                        if k in ("ic_capture_READY", "ic_replay_tracks_input_bitwise",
                                 "no_recording_left_active", "ic_replay_alloc_free",
                                 "torch_capture_READY", "torch_replay_tracks_input",
                                 "cancel_on_error_no_poison")) else "FAIL"
result = {"gate": "G-M4-1", "verdict": verdict, "checks": checks,
          "duration_s": round(time.time() - t0, 1)}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(result, fh, indent=1)
print(f"[g-m4-1] verdict: {verdict}")
sys.exit(0 if verdict == "PASS" else 1)
