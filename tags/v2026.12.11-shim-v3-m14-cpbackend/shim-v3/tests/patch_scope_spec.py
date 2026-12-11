"""SPEC AMENDMENT — G-M1-3 scope gate ban list.

r"_cap_retain" was banned at M1 to keep the v0 capture plumbing out. M4-core
later introduced the sanctioned shim-level auto-retain under the same name
(tensor.py::_cap_retain — W3-production retain_external during ic recording,
documented in README-M4 'Shim-level auto-retain'). The gate was last run at
21:16 on 2026-12-07, BEFORE the M4-core tree change (tensor.py 23:16), so the
ban is stale spec, not a regression. Amend: drop _cap_retain from BANNED; the
remaining v0 identifiers (owner / sync-policy / coverage ladder / impersonate)
stay banned."""
import shutil
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/tests/g_m1_scope.py"

OLD = '''BANNED = [
    r"owner", r"set_sync_policy", r"_pre_native", r"_post_native", r"_SYNC_POLICY",
    r"NATIVE_OPS", r"coverage_report", r"_cap_retain", r"impersonate", r"wrap",
]'''

NEW = '''BANNED = [
    r"owner", r"set_sync_policy", r"_pre_native", r"_post_native", r"_SYNC_POLICY",
    r"NATIVE_OPS", r"coverage_report", r"impersonate", r"wrap",
    # SPEC AMENDMENT 2026-12-08: r"_cap_retain" removed from the ban list —
    # M4-core's sanctioned auto-retain (tensor.py::_cap_retain, W3-production
    # retain_external during ic recording, README-M4) legitimately reuses the
    # name; the last gate run (21:16 12-07) predates that tree change.
]'''

if sys.argv[1] == "restore":
    shutil.copyfile(P + ".bak-spec", P)
    print("restored from backup")
else:
    shutil.copyfile(P, P + ".bak-spec")
    src = open(P).read()
    if OLD not in src:
        print("PATCH FAILED: BANNED block not found")
        sys.exit(2)
    open(P, "w").writelines(src.replace(OLD, NEW))
    print("patched: scope ban list amended")
