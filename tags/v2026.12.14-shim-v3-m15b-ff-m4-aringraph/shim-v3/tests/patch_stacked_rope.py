"""M7 quick-win — STACKED ROPE for CapturedStaticDecoder.

Replaces per-layer buffers q2/k2/q_rope/k_rope with stacked (L, ...) ic
tensors plus per-layer narrow views (segments/captures unchanged), and
computes the whole-token per-head norm + rotation in ONE vectorized torch
sequence per step instead of 2L launch groups. Append-order fix preserved:
rope still computed BEFORE the per-layer append. Backups *.bak-stackrope.
"""
import shutil
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/infinitorch/hf/models/qwen3.py"

OLD_BUFS = '''        self.q2 = [mk(1, H * HD) for _ in range(L)]
        self.k2 = [mk(1, KV * HD) for _ in range(L)]
        self.v2 = [mk(1, KV * HD) for _ in range(L)]
        self.q_rope = [mk(1, H, 1, HD) for _ in range(L)]
        self.k_rope = [mk(1, KV, 1, HD) for _ in range(L)]'''

NEW_BUFS = '''        # M7 quick-win: stack q2/k2/q_rope/k_rope across layers — the eager
        # rope step then runs ONCE per token over (L, ...) instead of 2L
        # launch groups. Per-layer narrow views keep segments identical.
        self.q2s = mk(L, H * HD)
        self.k2s = mk(L, KV * HD)
        self.q_rope_s = mk(L, H, 1, HD)
        self.k_rope_s = mk(L, KV, 1, HD)
        self.q2 = [self.q2s.narrow(0, li, 1) for li in range(L)]
        self.k2 = [self.k2s.narrow(0, li, 1) for li in range(L)]
        self.v2 = [mk(1, KV * HD) for _ in range(L)]
        self.q_rope = [self.q_rope_s.narrow(0, li, 1) for li in range(L)]
        self.k_rope = [self.k_rope_s.narrow(0, li, 1) for li in range(L)]
        self.wq_s = _torch.stack([layer.self_attn.q_norm.weight for layer in self.layers]).view(L, 1, 1, HD)
        self.wkn_s = _torch.stack([layer.self_attn.k_norm.weight for layer in self.layers]).view(L, 1, 1, HD)'''

OLD_STEP = '''        for li in range(self.L):
            self.coord.replay(f"proj_{li}")
            # FIX (rope-order defect): compute THIS token's rope BEFORE the
            # append. The old order appended k_rope[li] as written by the
            # PREVIOUS step's attn segment (stale k at the current position).
            # Per-head q_norm/k_norm once, matching the eager path.
            wqn = self._get_w(self.layers[li].self_attn.q_norm.weight).to_torch()
            wkn = self._get_w(self.layers[li].self_attn.k_norm.weight).to_torch()
            q4 = self._rope_rn(self.q2v[li].view(1, self.H, 1, self.HD), wqn)
            k4 = self._rope_rn(self.k2v[li].view(1, self.KV, 1, self.HD), wkn)
            self.q_rope[li].to_torch().copy_(q4 * self.cos + rh_t(q4) * self.sin)
            self.k_rope[li].to_torch().copy_(k4 * self.cos + rh_t(k4) * self.sin)'''

NEW_STEP = '''        # M7 (stacked rope): per-head norm + rotation for ALL layers in one
        # vectorized sequence, BEFORE the per-layer appends (append-order fix
        # preserved — current-token k, not stale).
        q4s = self._rope_rn(self.q2s.to_torch().view(self.L, self.H, 1, self.HD), self.wq_s)
        k4s = self._rope_rn(self.k2s.to_torch().view(self.L, self.KV, 1, self.HD), self.wkn_s)
        self.q_rope_s.to_torch().copy_(q4s * self.cos + rh_t(q4s) * self.sin)
        self.k_rope_s.to_torch().copy_(k4s * self.cos + rh_t(k4s) * self.sin)
        for li in range(self.L):
            self.coord.replay(f"proj_{li}")'''

if sys.argv[1] == "restore":
    shutil.copyfile(P + ".bak-stackrope", P)
    print("restored from backup")
else:
    shutil.copyfile(P, P + ".bak-stackrope")
    src = open(P).read()
    for name, old, new in [("buffers", OLD_BUFS, NEW_BUFS), ("step-rope", OLD_STEP, NEW_STEP)]:
        if old not in src:
            print(f"PATCH FAILED: {name} not found")
            sys.exit(2)
        src = src.replace(old, new)
        print(f"patched: {name}")
    open(P, "w").writelines(src)
    print("all patches applied")
