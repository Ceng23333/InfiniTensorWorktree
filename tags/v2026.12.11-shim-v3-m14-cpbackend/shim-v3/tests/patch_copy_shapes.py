import shutil
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/infinitorch/hf/models/qwen3.py"
pairs = [
    ("            self._qs[li].copy_(self.q2v[li])",
     "            self._qs[li].copy_(self.q2v[li].view(H, HD))"),
    ("            self._ks[li].copy_(self.k2v[li])",
     "            self._ks[li].copy_(self.k2v[li].view(KV, HD))"),
]
shutil.copyfile(P, P + ".bak-copysize")
src = open(P).read()
n = 0
for old, new in pairs:
    if new in src:
        continue
    if old in src:
        src = src.replace(old, new)
        n += 1
open(P, "w").writelines(src)
print(f"fixed {n} copy lines")
