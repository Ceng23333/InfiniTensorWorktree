"""FIX — wire guarded_exit into gate_a_entry_v3.py (F-3 boundary guard),
after evidence JSON is written."""
import shutil
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/tests/gate_a_entry_v3.py"

if sys.argv[1] == "restore":
    shutil.copyfile(P + ".bak-guard2", P)
    print("restored from backup")
else:
    shutil.copyfile(P, P + ".bak-guard2")
    src = open(P).read()
    if "guarded_exit" in src:
        print("already patched")
        sys.exit(0)
    src += '''

# FIX (F-3 boundary guard): evidence on disk — leave via guarded_exit.
from infinitorch.teardown_guard import guarded_exit
guarded_exit(0, "gate-a complete")
'''
    open(P, "w").writelines(src)
    print("patched: guarded_exit wired")
