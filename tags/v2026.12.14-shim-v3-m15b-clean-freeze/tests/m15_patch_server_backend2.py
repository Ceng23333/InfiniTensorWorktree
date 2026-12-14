#!/usr/bin/env python
"""M15 WA.0 part 2 — the AsyncLLMEngine model_backend param + EngineConfig
plumb (region-scoped to class AsyncLLMEngine; the LLM class already has it).
Idempotent. Verbatim anchors from the deployed llm.py."""
import os

IL = os.environ.get(
    "IL",
    "/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree"
    "-qwen3-235b/InfiniLM")
path = os.path.join(IL, "python/infinilm/llm/llm.py")
src = open(path, encoding="utf-8").read()

aclass = src.find("class AsyncLLMEngine")
assert aclass > 0
head, region = src[:aclass], src[aclass:]
changed = False

old_sig = ("        enable_prefix_caching: bool = True,\n    ):\n"
           "        \"\"\"Initialize AsyncLLMEngine.")
new_sig = ("        enable_prefix_caching: bool = True,\n"
           "        model_backend: str = \"native\",\n    ):\n"
           "        \"\"\"Initialize AsyncLLMEngine.")
if "model_backend: str = \"native\"" in region:
    print("[m15wa0b] AsyncLLMEngine param already present")
else:
    assert old_sig in region, "async signature anchor not found"
    region = region.replace(old_sig, new_sig, 1)
    changed = True
    print("[m15wa0b] AsyncLLMEngine param added")

old_cfg = ("        config = EngineConfig(\n"
           "            model_path=model_path,\n"
           "            draft_model_path=draft_model_path,")
new_cfg = ("        config = EngineConfig(\n"
           "            model_backend=model_backend,\n"
           "            model_path=model_path,\n"
           "            draft_model_path=draft_model_path,")
if "model_backend=model_backend" in region:
    print("[m15wa0b] AsyncLLMEngine plumb already present")
else:
    assert old_cfg in region, "async EngineConfig anchor not found"
    region = region.replace(old_cfg, new_cfg, 1)
    changed = True
    print("[m15wa0b] AsyncLLMEngine EngineConfig plumb added")

if changed:
    open(path, "w", encoding="utf-8").write(head + region)
    print("[m15wa0b] llm.py WRITTEN")
else:
    print("[m15wa0b] llm.py: no changes")
print("[m15wa0b] DONE")
