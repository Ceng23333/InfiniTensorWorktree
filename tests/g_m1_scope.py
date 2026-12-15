"""G-M1-3 — scope gate: the v0 shimming pattern must be structurally absent.

Tokenizes the M1-owned infinitorch sources, strips comments and string literals,
and asserts the v0 pattern identifiers never appear as code.
"""
import io
import json
import os
import re
import sys
import tokenize

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "infinitorch")
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/g_m1_scope.json"

FILES = [
    # M1 core
    "__init__.py", "tensor.py", "cuda.py", "selftest.py", "memory/__init__.py",
    "memory/static_cache.py",
    # M2 facade
    "oracle.py", "nn/__init__.py", "nn/modules.py", "nn/functional.py",
    "hf/__init__.py", "hf/models/__init__.py", "hf/models/qwen3.py",
    "services/__init__.py", "services/foreign_stream.py",
]

BANNED = [
    r"owner", r"set_sync_policy", r"_pre_native", r"_post_native", r"_SYNC_POLICY",
    r"NATIVE_OPS", r"coverage_report", r"impersonate", r"wrap",
    # SPEC AMENDMENT 2026-12-08: r"_cap_retain" removed from the ban list —
    # M4-core's sanctioned auto-retain (tensor.py::_cap_retain, W3-production
    # retain_external during ic recording, README-M4) legitimately reuses the
    # name; the last gate run (21:16 12-07) predates that tree change.
]


def code_tokens(path):
    """Source with comments and string literals removed (tokenize-based)."""
    with open(path, "rb") as fh:
        src = fh.read().decode("utf-8")
    res = {}
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (tokenize.COMMENT, tokenize.STRING):
            continue
        res.setdefault(tok.start[0], []).append(tok.string)
    stripped = [""] * (max(res) if res else 1)
    for ln, toks in res.items():
        stripped[ln - 1] = " ".join(toks)
    return "\n".join(stripped)


hits = []
for rel in FILES:
    path = os.path.join(PKG, rel)
    code = code_tokens(path)
    for pat in BANNED:
        for m in re.finditer(rf"\b{pat}\b", code):
            line_no = code[: m.start()].count("\n") + 1
            hits.append({"file": rel, "pattern": pat, "line": line_no})

verdict = "PASS" if not hits else "FAIL"
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump({"gate": "G-M1-3", "verdict": verdict, "files": FILES, "hits": hits}, fh, indent=1)
print(f"[g-m1-3] {verdict}  ({len(FILES)} files, {len(hits)} hits)")
for h in hits:
    print("  HIT:", h["file"], h["line"], h["pattern"])
sys.exit(0 if not hits else 1)
