"""M7 quick-win v2 (SAFE) — batched rope math via torch-side staging.

v1 crashed natively: ic narrow views as captured-segment operands are not
supported. v2 keeps every ic buffer exactly as before; it only batches the
fp32 norm/rotate math over torch-side staging tensors and does per-layer
copies. Launch math at L=56: ~4L+12 (~236) vs ~20L (~1120) before.
Backups *.bak-stackrope2.
"""
import shutil
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/infinitorch/hf/models/qwen3.py"

OLD_BUFS = '''        self.q2v = [b.to_torch() for b in self.q2]
        self.k2v = [b.to_torch() for b in self.k2]
        self.v2v = [b.to_torch() for b in self.v2]'''

NEW_BUFS = '''        self.q2v = [b.to_torch() for b in self.q2]
        self.k2v = [b.to_torch() for b in self.k2]
        self.v2v = [b.to_torch() for b in self.v2]
        # M7: torch-side staging for batched rope math (all layers, one op)
        self._qs = _torch.empty(L, H, HD, dtype=_torch.bfloat16, device=self.torch_dev)
        self._ks = _torch.empty(L, KV, HD, dtype=_torch.bfloat16, device=self.torch_dev)
        self._qr = _torch.empty(L, H, HD, dtype=_torch.bfloat16, device=self.torch_dev)
        self._kr = _torch.empty(L, KV, HD, dtype=_torch.bfloat16, device=self.torch_dev)
        self.wq_s = _torch.stack([layer.self_attn.q_norm.weight for layer in self.layers]).view(L, 1, 1, HD)
        self.wkn_s = _torch.stack([layer.self_attn.k_norm.weight for layer in self.layers]).view(L, 1, 1, HD)
        self._qs_v = self._qs.view(L, 1, H, 1, HD)
        self._ks_v = self._ks.view(L, 1, KV, 1, HD)'''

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

NEW_STEP = '''        # M7 (batched rope): gather all layers' q2/k2 into torch staging,
        # norm+rotate ALL layers in one vectorized sequence, then scatter the
        # rotated k into the ic buffers before the appends (append-order fix
        # preserved — current-token k). ~4L launches vs ~20L before.
        for li in range(self.L):
            self.coord.replay(f"proj_{li}")
            self._qs[li].copy_(self.q2v[li].view(H, HD))
            self._ks[li].copy_(self.k2v[li].view(KV, HD))
        q4s = self._rope_rn(self._qs_v, self.wq_s)
        k4s = self._rope_rn(self._ks_v, self.wkn_s)
        q_rot = q4s * self.cos + rh_t(q4s) * self.sin
        k_rot = k4s * self.cos + rh_t(k4s) * self.sin
        self._qr.copy_(q_rot.reshape(self.L, H, HD))
        self._kr.copy_(k_rot.reshape(self.L, KV, HD))
        for li in range(self.L):
            self.q_rope[li].to_torch().copy_(self._qr[li].view(1, H, 1, HD))
            self.k_rope[li].to_torch().copy_(self._kr[li].view(1, KV, 1, HD))'''

if sys.argv[1] == "restore":
    shutil.copyfile(P + ".bak-stackrope2", P)
    print("restored from backup")
else:
    shutil.copyfile(P, P + ".bak-stackrope2")
    src = open(P).read()
    for name, old, new in [("staging-buffers", OLD_BUFS, NEW_BUFS), ("step-rope", OLD_STEP, NEW_STEP)]:
        if old not in src:
            print(f"PATCH FAILED: {name} not found")
            sys.exit(2)
        src = src.replace(old, new)
        print(f"patched: {name}")
    open(P, "w").writelines(src)
    print("all patches applied")
