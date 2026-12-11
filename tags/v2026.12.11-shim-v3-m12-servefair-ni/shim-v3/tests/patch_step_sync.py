"""FIX 2 — CapturedStaticDecoder.step must sync the ic stream before returning
logits. torch.cuda.synchronize does NOT cover ic-side work, so callers read
stale logits (the 'token 0' readings). IT_DBG2 paths synced via
context.sync_stream() which is why debug numbers looked sane."""
import shutil
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/infinitorch/hf/models/qwen3.py"

OLD = '''        C.rms_norm_(self.norm_out._u, self.h._u, self._get_w(self.model.model.norm.weight)._u, self.cfg.rms_norm_eps)
        C.matmul_(self.logits._u, self.norm_out._u, self._get_w(self.model.lm_head.weight)._u, 1.0)
        return self.logits'''

NEW = '''        C.rms_norm_(self.norm_out._u, self.h._u, self._get_w(self.model.model.norm.weight)._u, self.cfg.rms_norm_eps)
        C.matmul_(self.logits._u, self.norm_out._u, self._get_w(self.model.lm_head.weight)._u, 1.0)
        # FIX: sync the ic stream before returning — torch.cuda.synchronize
        # does not cover ic-side work, so callers read stale logits.
        from infinicore import context as _ctx
        _ctx.sync_stream()
        return self.logits'''

if sys.argv[1] == "restore":
    shutil.copyfile(P + ".bak-syncfix", P)
    print("restored from backup")
else:
    shutil.copyfile(P, P + ".bak-syncfix")
    src = open(P).read()
    if OLD not in src:
        print("PATCH FAILED: tail pattern not found")
        sys.exit(2)
    open(P, "w").writelines(src.replace(OLD, NEW))
    print("patched: step() ic-stream sync")
