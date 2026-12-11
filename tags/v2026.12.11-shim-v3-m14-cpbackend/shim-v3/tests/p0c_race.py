import sys

FORK = "/private/zenghua/worktrees-xstream-20261207"
sys.path.insert(0, FORK + "/InfiniTensorWorktree-qwen3-235b/InfiniLM/python")
sys.path.insert(0, FORK + "/infini-torch-shim")

import torch  # noqa: E402
import infinicore as C  # noqa: E402
from infinitorch.tensor import wrap, matmul  # noqa: E402

dt = torch.bfloat16
dev = "cuda:0"
torch.manual_seed(0)
C.context.set_device(C.device("mars", 0))

ic_stream = int(C.context.get_stream())

mode = sys.argv[1] if len(sys.argv) > 1 else "race"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20

big1 = torch.randn(4096, 4096, dtype=dt, device=dev)
big2 = torch.randn(4096, 4096, dtype=dt, device=dev)
A = torch.zeros(256, 512, dtype=dt, device=dev)
W = torch.randn(256, 512, dtype=dt, device=dev)

ext = None
if mode == "shared":
    ext = torch.cuda.ExternalStream(ic_stream)
    print(f"[p0c] ExternalStream(ic) constructed: ok")

# Race test: torch SLOWLY writes A=v1 on the torch stream; ic fill A=v2 on the
# ic stream immediately after (no sync). Same stream => ic fill is ordered
# after the slow write => final A == v2 always. Different streams => the fast
# ic fill usually wins the race => final A == v1.
v2_wins = 0
v1_wins = 0
for i in range(N):
    v1 = float((i % 5) + 10)
    v2 = float(i + 100)
    A1 = torch.full_like(A, v1)
    if mode == "shared":
        with torch.cuda.stream(ext):
            # slow write ON IC STREAM: A = (big1 @ big2)[0:256, 0:512] filled v1
            slow = big1 @ big2
            A.copy_(torch.full_like(A, v1))
            # ic write also on ic stream (via facade native op)
            got = wrap(matmul(wrap(A), wrap(W.t())))._t
            A.copy_(torch.full_like(A, v2))
            C.context.sync_stream()  # one sync at read boundary
            final = A.float().max().item()
    else:
        # slow write on torch stream
        slow = big1 @ big2
        A.copy_(torch.full_like(A, v1))
        # ic fill (native, ic stream) racing with the slow torch write:
        # route the fill through the ic copy_ op on a facade view
        src = torch.full_like(A, v2)
        t_dst, t_src = wrap(A), wrap(src)
        t_dst.copy_(t_src)
        torch.cuda.synchronize()
        final = A.float().max().item()
    if abs(final - v2) < 0.5:
        v2_wins += 1
    else:
        v1_wins += 1
        print(f"[p0c] iter {i}: final={final:.1f} expected v2={v2} (v1={v1})")

print(f"[p0c] mode={mode} iters={N} ic-fill-ordered(v2)={v2_wins} racing(v1)={v1_wins}")
if mode == "plain":
    print("[p0c] VERDICT:", "SAME-STREAM-SERIALIZED" if v1_wins == 0 else "DIFFERENT-STREAMS")
