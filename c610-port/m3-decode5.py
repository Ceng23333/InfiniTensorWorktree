import os
import sys
import json

D = "/models/minicpm5.16a3.v0314-st"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["VLLM_PLUGINS"] = ""
sys.path.insert(0, D)

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(D, trust_remote_code=True)

ANCHORED = [130072, 8448, 70, 47, 2928, 454, 279, 54175, 1378, 32581,
            111381, 47, 130073, 130072, 130071]
NEW = [130072, 8448, 70, 47, 2928, 293, 701, 32, 1007, 111381, 47,
       130073, 130072, 130071]

print("ANCHORED15:", repr(tok.decode(ANCHORED)))
print("NEW14     :", repr(tok.decode(NEW)))

prompt = "Q: What is 15 + 27? A:"
for kwargs in ({}, {"enable_thinking": True}, {"enable_thinking": False}):
    try:
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                      tokenize=True, add_generation_prompt=True,
                                      **kwargs)
        print(f"TEMPLATE {kwargs}: n={len(ids)} ids={list(ids)}")
    except Exception as e:
        print(f"TEMPLATE {kwargs}: failed {e}")

plain = tok(prompt)["input_ids"]
print("PLAIN     :", plain)
print("DECODE-DONE")
