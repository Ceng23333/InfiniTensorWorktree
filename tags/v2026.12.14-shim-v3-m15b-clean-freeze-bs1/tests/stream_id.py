"""P0 stream-identity check (frozen libp0 p0_compare_streams) — M0 race-gate evidence."""
import ctypes

LIB = "/private/zenghua/worktrees-xstream-20261207/build-p0/libp0.so"
import shutil
import os

src_candidates = ["/tmp/libp0.so"]
dst_dir = "/private/zenghua/worktrees-xstream-20261207/build-p0"
if not os.path.exists(LIB):
    os.makedirs(dst_dir, exist_ok=True)
    for c in src_candidates:
        if os.path.exists(c):
            shutil.copy(c, LIB)
            break

lib = ctypes.CDLL(LIB)
lib.p0_compare_streams()
