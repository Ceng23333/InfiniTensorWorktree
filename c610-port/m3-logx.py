import re

L = "/fx/m3_boot.log"
want = ("emb", "ids[:", "pos[:", "dlayer model.layers.0", "dlayer model.layers.1", "attnL", "FULL0", "FULL1 ", "FULL2 ", "FULL3 ", "L1 split", "logits#")
n = 0
with open(L, errors="replace") as f:
    for i, line in enumerate(f, 1):
        if "[M3DBG2]" not in line:
            continue
        if any(w in line for w in want):
            print(f"{i}: {line.rstrip()}")
            n += 1
        if n > 70:
            print("...(truncated)")
            break
print("EXTRACT-DONE")
