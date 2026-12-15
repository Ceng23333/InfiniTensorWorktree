import shutil

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/infinitorch/hf/models/qwen3.py"
shutil.copyfile(P, P + ".bak-copysize2")
src = open(P).read()
src = src.replace("self.q2v[li].view(H, HD)", "self.q2v[li].view(self.H, self.HD)")
src = src.replace("self.k2v[li].view(KV, HD)", "self.k2v[li].view(self.KV, self.HD)")
open(P, "w").writelines(src)
print("patched self.H/self.KV views")
