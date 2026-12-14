#!/usr/bin/env python
"""M15 WA.0 round 3 — pass model_backend from main() into InferenceServe
(the constructor param + lifespan pass already landed in round 1)."""
import os

IL = os.environ.get(
    "IL",
    "/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree"
    "-qwen3-235b/InfiniLM")
path = os.path.join(IL, "python/infinilm/server/inference_server.py")
src = open(path, encoding="utf-8").read()

old = "    server = InferenceServer(\n        model_path=cfg.model,\n"
new = ("    server = InferenceServer(\n        model_path=cfg.model,\n"
       "        model_backend=cfg.model_backend,\n")
if "model_backend=cfg.model_backend" in src:
    print("[m15wa0c] main() plumb already present")
else:
    assert old in src, "main() InferenceServer anchor not found"
    src = src.replace(old, new, 1)
    open(path, "w", encoding="utf-8").write(src)
    print("[m15wa0c] main() plumb added")
print("[m15wa0c] DONE")
