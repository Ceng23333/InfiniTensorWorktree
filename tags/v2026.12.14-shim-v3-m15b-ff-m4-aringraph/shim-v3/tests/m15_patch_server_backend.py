#!/usr/bin/env python
"""M15 WA.0 — additive server plumbing for the model_backend seam knob.

The production server + AsyncLLMEngine predate the M4-S1 shim slot's
serving use: neither passes model_backend down to EngineConfig. This patch
(ALL additive, idempotent, fail-loud on unexpected anchors):
  1. base_config.py: --model-backend argparse arg + attribute
  2. inference_server.py: __init__ param + store + lifespan pass-through
  3. llm.py AsyncLLMEngine: __init__ param + EngineConfig plumb
llm.py's LLM class already accepts model_backend (line ~574) — untouched.
"""
import os

IL = os.environ.get(
    "IL",
    "/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree"
    "-qwen3-235b/InfiniLM")


def patch(path, edits):
    src = open(path, encoding="utf-8").read()
    changed = False
    for old, new, guard in edits:
        if guard in src:
            print(f"[m15wa0] {os.path.basename(path)}: already patched "
                  f"({guard[:30]!r} present)")
            continue
        assert old in src, f"{path}: anchor not found: {old[:60]!r}"
        src = src.replace(old, new, 1)
        changed = True
    if changed:
        open(path, "w", encoding="utf-8").write(src)
        print(f"[m15wa0] {os.path.basename(path)}: PATCHED")
    else:
        print(f"[m15wa0] {os.path.basename(path)}: no changes")


# 1) BaseConfig — CLI knob + attribute
patch(os.path.join(IL, "python/infinilm/base_config.py"), [
    ("        self._add_common_args()\n        self.args, self.extra = "
     "self.parser.parse_known_args()",
     "        self._add_common_args()\n        # M15 W3': the model_backend "
     "seam knob (additive; the M4-S1 shim slot is the designed consumer —\n"
     "        # model_runner duck-typed InferEngine position).\n"
     "        self.parser.add_argument(\"--model-backend\", default=\"native\")"
     "\n        self.args, self.extra = self.parser.parse_known_args()",
     "--model-backend"),
    ("        self.block_size = self.args.block_size",
     "        self.block_size = self.args.block_size\n"
     "        self.model_backend = self.args.model_backend",
     "self.model_backend = self.args.model_backend"),
])

# 2) inference_server — param + store + lifespan pass
patch(os.path.join(IL, "python/infinilm/server/inference_server.py"), [
    ("        enable_prefix_caching: bool = True,\n"
     "        pre_transpose: bool = False,\n    ):\n"
     "        \"\"\"Initialize inference server.",
     "        enable_prefix_caching: bool = True,\n"
     "        model_backend: str = \"native\",\n"
     "        pre_transpose: bool = False,\n    ):\n"
     "        self.model_backend = model_backend  # M15 W3' seam knob\n"
     "        \"\"\"Initialize inference server.",
     "self.model_backend = model_backend"),
    ("                enable_prefix_caching=self.enable_prefix_caching,\n"
     "                pre_transpose=self.pre_transpose,\n"
     "            )",
     "                enable_prefix_caching=self.enable_prefix_caching,\n"
     "                model_backend=self.model_backend,\n"
     "                pre_transpose=self.pre_transpose,\n            )",
     "model_backend=self.model_backend"),
])

# 3) AsyncLLMEngine — param + EngineConfig plumb
patch(os.path.join(IL, "python/infinilm/llm/llm.py"), [
    ("        use_legacy_moe: bool = False,\n"
     "        enable_prefix_caching: bool = True,\n    ):\n"
     "        \"\"\"Initialize AsyncLLMEngine.",
     "        use_legacy_moe: bool = False,\n"
     "        enable_prefix_caching: bool = True,\n"
     "        model_backend: str = \"native\",\n    ):\n"
     "        \"\"\"Initialize AsyncLLMEngine.",
     "model_backend: str = \"native\""),
])
src = open(os.path.join(IL, "python/infinilm/llm/llm.py"),
           encoding="utf-8").read()
# plumb into the AsyncLLMEngine EngineConfig call (the one AFTER line 769)
aclass = src.find("class AsyncLLMEngine")
assert aclass > 0
region = src[aclass:]
if "model_backend=model_backend" in region:
    print("[m15wa0] llm.py: AsyncLLMEngine plumb already present")
else:
    anchor = "            config = EngineConfig(\n"
    assert anchor in region, "AsyncLLMEngine EngineConfig anchor not found"
    region = region.replace(
        anchor, anchor + "                model_backend=model_backend,\n", 1)
    src = src[:aclass] + region
    open(os.path.join(IL, "python/infinilm/llm/llm.py"), "w",
         encoding="utf-8").write(src)
    print("[m15wa0] llm.py: AsyncLLMEngine EngineConfig plumbed")

print("[m15wa0] PATCH DONE — verify: server --help shows --model-backend")
