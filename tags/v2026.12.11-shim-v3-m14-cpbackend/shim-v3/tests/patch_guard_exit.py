"""FIX 5 — wire guarded_exit into g_m4_replay_decode.py (F-3 boundary guard).

The evidence JSON is written just before the final verdict print; replace the
natural exit with guarded_exit so the F-3 teardown storm/hang never runs.
Exit code semantics preserved: PASS → 0, else 1."""
import shutil
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/tests/g_m4_replay_decode.py"

OLD = '''print(f"[g-m4-3] verdict: {verdict} | replay {cap_ms_tok:.1f} vs eager {eager_ms_tok:.1f} ms/tok "
      f"({result['speedup_vs_eager']}x) | parity={parity} alloc_free={alloc_free}")
sys.exit(0 if verdict == "PASS" else 1)'''

NEW = '''print(f"[g-m4-3] verdict: {verdict} | replay {cap_ms_tok:.1f} vs eager {eager_ms_tok:.1f} ms/tok "
      f"({result['speedup_vs_eager']}x) | parity={parity} alloc_free={alloc_free}")
# FIX 5 (F-3 boundary guard): evidence is on disk — leave via guarded_exit so
# the vendor exit-path storm/hang never runs. Exit code preserved.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from infinitorch.teardown_guard import guarded_exit
guarded_exit(0 if verdict == "PASS" else 1)'''

if sys.argv[1] == "restore":
    shutil.copyfile(P + ".bak-guard", P)
    print("restored from backup")
else:
    shutil.copyfile(P, P + ".bak-guard")
    src = open(P).read()
    if "guarded_exit" in src:
        print("already patched")
        sys.exit(0)
    if OLD not in src:
        print("PATCH FAILED: tail pattern not found")
        sys.exit(2)
    open(P, "w").writelines(src.replace(OLD, NEW))
    print("patched: guarded_exit wired")
