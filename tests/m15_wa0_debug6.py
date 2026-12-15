"""M15 debug 6 — definitive pybind internals evidence."""
import builtins
import glob
import sys

for tree in ("/private/zenghua/tools/pybind11-2.13.6/pybind11/include",
             "/opt/conda/lib/python3.10/site-packages/pybind11/include"):
    hits = []
    for f in glob.glob(tree + "/pybind11/detail/internals.h"):
        for line in open(f, encoding="utf-8", errors="ignore"):
            if "PYBIND11_INTERNALS_VERSION" in line and "define" in line:
                hits.append(line.strip()[:100])
    print(f"{tree}:\n  {hits[:3]}")

import torch  # noqa: E402  (runtime deps first)

IL = "/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree" \
     "-qwen3-235b/InfiniLM"
sys.path.insert(0, IL + "/python")
import infinilm.lib._infinilm as M  # noqa: E402  (deployed _infinilm)
import infinicore  # noqa: E402  (MY rebuilt _infinicore)

keys = [a for a in dir(builtins) if "pybind" in a.lower()]
print("builtins pybind internals keys:", keys)
d = infinicore.device("mars", 0)
print("ic type instance:", repr(d._underlying.type),
      "| type module:", type(d._underlying.type).__module__)
# is the deployed _infinilm's InferEngine able to see the ic Type cast?
print("M15_DEBUG6_DONE")
