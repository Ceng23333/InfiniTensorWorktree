"""FIX — gate_a_entry_v3.py missing import (NameError crashed the parity stage
before it could run)."""
import shutil
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/tests/gate_a_entry_v3.py"

OLD = 'hf_cfg = AutoConfig.from_pretrained(MODEL_DIR)'
NEW = '''from transformers import AutoModelForCausalLM
hf_cfg = AutoConfig.from_pretrained(MODEL_DIR)'''

if sys.argv[1] == "restore":
    shutil.copyfile(P + ".bak-import", P)
    print("restored from backup")
else:
    shutil.copyfile(P, P + ".bak-import")
    src = open(P).read()
    if "from transformers import AutoModelForCausalLM" in src:
        print("already patched")
        sys.exit(0)
    if OLD not in src:
        print("PATCH FAILED: anchor not found")
        sys.exit(2)
    open(P, "w").writelines(src.replace(OLD, NEW))
    print("patched: AutoModelForCausalLM import")
