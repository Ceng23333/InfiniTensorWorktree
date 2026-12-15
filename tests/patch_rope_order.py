"""FIX — CapturedStaticDecoder rope/append order defect.

Defect: step() appends k_rope[li] to the KV arena BEFORE the attn segment
writes the current token's rotated k into k_rope[li]. The arena therefore
receives the PREVIOUS token's k (or capture-warmup garbage on the first step)
at the current position, corrupting attention from layer 0 of step 1.

Fix: compute q/k rope for the CURRENT token eagerly in step() (before the
append — position varies per step anyway); the captured torch attn segment
keeps only scores/softmax/AV over the padded arena (reading the pre-written
q_rope/k_rope buffers). Also removes seg_proj's wrong-axis (global-row)
q_norm/k_norm application — per-head norms now happen once, in the eager rope
step (matching the eager path's single per-head application).

Creates qwen3.py.bak-ropefix; run with 'restore' to revert.
"""
import shutil
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/infinitorch/hf/models/qwen3.py"

OLD_ATTN = '''            def attn_seg(li=li, q_rope_ic=self.q_rope[li], k_rope_ic=self.k_rope[li],
                         qv=self.q2v[li], kv=self.k2v[li]):
                import torch.nn.functional as F
                # eager-tier norm inside the torch segment (norms are 5% of step;
                # captured here as torch kernels over the fixed ic buffers)
                wqn, wkn = W(attn.q_norm.weight), W(attn.k_norm.weight)
                def rn(x, w):
                    xf = x.float()
                    return (w.to_torch() * (xf * _torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + c.rms_norm_eps)).to(x.dtype))
                q4 = rn(qv.view(1, self.H, 1, self.HD), wqn)
                k4 = rn(kv.view(1, self.KV, 1, self.HD), wkn)
                q_rot = q4 * self.cos + rh_t(q4) * self.sin
                k_rot = k4 * self.cos + rh_t(k4) * self.sin
                q_rope_ic.to_torch().copy_(q_rot)
                k_rope_ic.to_torch().copy_(k_rot)
'''

NEW_ATTN = '''            def attn_seg(li=li, q_rope_ic=self.q_rope[li], k_rope_ic=self.k_rope[li]):
                import torch.nn.functional as F
                # FIX (rope-order defect): q_rope/k_rope are written EAGERLY in
                # step() BEFORE the KV append (position varies per step); this
                # captured segment only does scores/softmax/AV over the padded
                # arena with fixed shapes.
                q_rot = q_rope_ic.to_torch()
                k_rot = k_rope_ic.to_torch()
'''

OLD_UPDATE = '''            self.coord.replay(f"proj_{li}")
            # E4/S1: append the current token's k/v BEFORE attention — the
            # captured torch segment reads the padded arena [0..max_len] with
            # the per-step mask admitting [0..t] (append is eager: position
            # varies per step, outside the graphs)
            self.cache.update(li, self.k_rope[li],
                              from_torch(self.v2v[li].view(1, self.KV, 1, self.HD).contiguous()))'''

NEW_UPDATE = '''            self.coord.replay(f"proj_{li}")
            # FIX (rope-order defect): compute THIS token's rope BEFORE the
            # append. The old order appended k_rope[li] as written by the
            # PREVIOUS step's attn segment (stale k at the current position).
            # Per-head q_norm/k_norm once, matching the eager path.
            wqn = self._get_w(self.layers[li].self_attn.q_norm.weight).to_torch()
            wkn = self._get_w(self.layers[li].self_attn.k_norm.weight).to_torch()
            q4 = self._rope_rn(self.q2v[li].view(1, self.H, 1, self.HD), wqn)
            k4 = self._rope_rn(self.k2v[li].view(1, self.KV, 1, self.HD), wkn)
            self.q_rope[li].to_torch().copy_(q4 * self.cos + rh_t(q4) * self.sin)
            self.k_rope[li].to_torch().copy_(k4 * self.cos + rh_t(k4) * self.sin)
            # E4/S1: append the current token's k/v BEFORE attention — the
            # captured torch segment reads the padded arena [0..max_len] with
            # the per-step mask admitting [0..t] (append is eager: position
            # varies per step, outside the graphs)
            self.cache.update(li, self.k_rope[li],
                              from_torch(self.v2v[li].view(1, self.KV, 1, self.HD).contiguous()))'''

OLD_HELPER = '''    def capture(self):
        self.coord.capture(*[n for n in self.coord._segments if not n.startswith("attn_")])'''

NEW_HELPER = '''    @staticmethod
    def _rope_rn(x4, w):
        """Per-head RMSNorm (fp32 math, matching the eager path) — input (1, n, 1, HD)."""
        xf = x4.float()
        return w * (xf * _torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-06)).to(x4.dtype)

    def capture(self):
        self.coord.capture(*[n for n in self.coord._segments if not n.startswith("attn_")])'''

OLD_SEGPROJ = '''                C.matmul_(self.v2[li]._u, self.ln[li]._u, W(wv)._u, 1.0)
                C.rms_norm_(self.q2[li]._u, self.q2[li]._u, W(wqn)._u, c.rms_norm_eps)
                C.rms_norm_(self.k2[li]._u, self.k2[li]._u, W(wkn)._u, c.rms_norm_eps)'''

NEW_SEGPROJ = '''                C.matmul_(self.v2[li]._u, self.ln[li]._u, W(wv)._u, 1.0)
                # FIX: q_norm/k_norm moved to the eager rope step (per-head,
                # once — the old in-segment application normalized the whole
                # (1, n*HD) row: wrong axis, and double-applied with attn_seg)'''

if sys.argv[1] == "restore":
    shutil.copyfile(P + ".bak-ropefix", P)
    print("restored from backup")
else:
    shutil.copyfile(P, P + ".bak-ropefix")
    src = open(P).read()
    for name, old, new in [("attn_seg", OLD_ATTN, NEW_ATTN),
                           ("update-order", OLD_UPDATE, NEW_UPDATE),
                           ("helper", OLD_HELPER, NEW_HELPER),
                           ("seg_proj-norm", OLD_SEGPROJ, NEW_SEGPROJ)]:
        if old not in src:
            print(f"PATCH FAILED: pattern {name} not found")
            sys.exit(2)
        src = src.replace(old, new)
        print(f"patched: {name}")
    open(P, "w").writelines(src)
    print("all patches applied")
