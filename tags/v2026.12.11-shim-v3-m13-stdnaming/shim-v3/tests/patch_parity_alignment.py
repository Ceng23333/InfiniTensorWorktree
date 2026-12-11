"""FIX 4 — g_m4_replay_decode.py parity comparison off-by-one.
cap_tail = [prefill_argmax] + step tokens; prefill_argmax == toks_ref[0], so
parity must compare cap_tail[1:] against ref_tail (= toks_ref[1:]). The old
line compared cap_tail[:n] vs ref_tail[:n] — misaligned by one."""
import shutil
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/tests/g_m4_replay_decode.py"

OLD = "parity = cap_tail[: len(ref_tail)] == ref_tail[: len(cap_tail)]"
NEW = "parity = cap_tail[1: len(ref_tail) + 1] == ref_tail"

if sys.argv[1] == "restore":
    shutil.copyfile(P + ".bak-tokenfix", P)
    print("restored from backup (tokenfix snapshot)")
else:
    shutil.copyfile(P, P + ".bak-parityfix")
    src = open(P).read()
    if OLD not in src:
        print("PATCH FAILED: parity line not found")
        sys.exit(2)
    open(P, "w").writelines(src.replace(OLD, NEW))
    print("patched: parity alignment")
