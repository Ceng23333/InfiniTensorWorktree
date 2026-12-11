"""FIX 3 — g_m4_replay_decode.py token-read indexing bug.

decoder.logits is 2-D (1, vocab): `lg.to_torch()[:, -1].argmax(-1)` takes the
last VOCAB entry (argmax of a single element = 0), not the last position.
The eager baseline's 3-D logits made `[:, -1, :]` work by accident of shape.
Fix: reshape to (1, V) before argmax."""
import shutil
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/tests/g_m4_replay_decode.py"

if sys.argv[1] == "restore":
    shutil.copyfile(P + ".bak-tokenfix", P)
    print("restored from backup")
else:
    shutil.copyfile(P, P + ".bak-tokenfix")
    src = open(P).read()
    n = src.count("lg.to_torch()[:, -1].argmax(-1)")
    src = src.replace("lg.to_torch()[:, -1].argmax(-1)",
                      "lg.to_torch().reshape(1, -1).argmax(-1)")
    open(P, "w").writelines(src)
    print(f"patched {n} occurrence(s)")
