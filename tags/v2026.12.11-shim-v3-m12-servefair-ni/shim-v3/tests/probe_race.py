"""probe_race.py — M0 stream-contract race probe (fresh rebuild, G-M0-2).

The historical probe source is not in the fork (finding F-1); this rebuilds its
semantics on the frozen primitives: unordered ic/torch streams race (v2
ordering), stream identity orders them (v3, `set_aten_stream_to_infinicore`).

Per iteration: torch fills a device buffer with 2.0 (async, torch's current
stream); an ic `add(x, x)` over the same zero-copy buffer launches immediately
on the ic stream with NO sync. If the ic read is ordered after the torch write,
y == 4.0 everywhere. If the streams are unordered, ic can read the pre-fill
1.0 -> y == 2.0 -> "raced".

  mode v2: torch on its own stream          -> expect raced (historically 20/20)
  mode v3: set_aten_stream_to_infinicore    -> expect 0/20

Usage: python probe_race.py --mode v2|v3 [--iters 20] [--device 6]
Exit 0 iff the mode's expectation holds.
"""
import argparse
import ctypes
import json
import os
import sys

import torch  # noqa: E402  (MetaX torch: cuda:* == mars:*)
import infinicore  # noqa: E402


def attach_v3():
    """Call infinicore::adaptor::set_aten_stream_to_infinicore() via its mangled symbol."""
    libs = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
    for d in libs:
        p = os.path.join(d, "libinfinicore_runtime.so")
        if os.path.exists(p):
            lib = ctypes.CDLL(p)
            sym = "_ZN10infinicore7adaptor29set_aten_stream_to_infinicoreEv"
            fn = getattr(lib, sym, None)
            if fn is None:
                print("[race] symbol not found:", sym)
                sys.exit(3)
            fn.restype = None
            fn.argtypes = []
            fn()
            print("[race] v3 stream attach called OK")
            return
    print("[race] libinfinicore_runtime.so not on LD_LIBRARY_PATH")
    sys.exit(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["v2", "v3"])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--device", type=int, default=6)
    ap.add_argument("--n", type=int, default=1 << 20)
    args = mode_args = None
    args = ap.parse_args()
    mode_args = args

    dev = f"cuda:{args.device}"
    torch.cuda.set_device(args.device)
    icdev = infinicore.device("mars", args.device)

    if mode_args.mode == "v3":
        attach_v3()

    f32 = infinicore.float32
    raced = 0
    for i in range(mode_args.iters):
        t = torch.full((mode_args.n,), 1.0, device=dev)
        torch.cuda.synchronize()
        x = infinicore.from_blob(t.data_ptr(), [mode_args.n], dtype=f32, device=icdev)
        t.fill_(2.0)                      # async on torch's current stream
        y = infinicore.add(x, x)          # ic op immediately — no sync (the race window)
        infinicore.sync_device()
        yn = y.to_numpy()
        bad = int((yn != 4.0).sum())
        if bad:
            raced += 1
            if raced == 1:
                print(f"[race] iter {i}: {bad}/{mode_args.n} wrong (saw min={yn.min()} max={yn.max()})")
        del t, x, y

    print(f"[race] mode={mode_args.mode}: {raced}/{mode_args.iters} raced")
    with open(f"probe_race_{mode_args.mode}.json", "w") as f:
        json.dump({"mode": mode_args.mode, "iters": mode_args.iters, "raced": raced,
                   "device": dev, "n": mode_args.n}, f, indent=2)
    ok = raced == 0 if mode_args.mode == "v3" else raced > 0
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
