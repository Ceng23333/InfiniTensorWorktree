"""Temporary edit: remove the double q_norm/k_norm application in
CapturedStaticDecoder.seg_proj (lines applying rms_norm_ to q2/k2 in place).
Creates qwen3.py.bak-fixnorm first; call with 'restore' to put it back."""
import shutil
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/infinitorch/hf/models/qwen3.py"

if sys.argv[1] == "restore":
    shutil.copyfile(P + ".bak-fixnorm", P)
    print("restored from backup")
else:
    shutil.copyfile(P, P + ".bak-fixnorm")
    src = open(P).read()
    lines = src.splitlines(keepends=True)
    drop = [i for i, l in enumerate(lines)
            if "C.rms_norm_(self.q2[li]._u, self.q2[li]._u" in l
            or "C.rms_norm_(self.k2[li]._u, self.k2[li]._u" in l]
    print(f"dropping lines {[i+1 for i in drop]}:")
    for i in drop:
        print("  " + lines[i].rstrip())
    for i in reversed(drop):
        del lines[i]
    open(P, "w").writelines(lines)
    print(f"removed {len(drop)} lines")
