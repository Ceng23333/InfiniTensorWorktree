"""FIX — gate_a_entry_v3.py parity stage: load the native-HF reference on a
second card (HF_DEV, default cuda:1). Shim (62.6 GiB) + HF (62 GiB) cannot
share one 63.59 GiB Mars card (F-M5a-3 class)."""
import shutil
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/tests/gate_a_entry_v3.py"

OLD = '''hf = AutoModelForCausalLM.from_pretrained(MODEL_DIR, config=hf_cfg,
                                          torch_dtype=real_torch.bfloat16).cuda(IDX).eval()
with real_torch.no_grad():
    hf_out = hf(input_ids=pids, use_cache=False).logits
    hf_greedy = hf.generate(pids, max_new_tokens=NEW, do_sample=False)'''

NEW = '''HF_DEV = os.environ.get("HF_DEV", "cuda:1")
hidx = int(HF_DEV.split(":")[-1])
pids_hf = pids.cuda(hidx)
hf = AutoModelForCausalLM.from_pretrained(MODEL_DIR, config=hf_cfg,
                                          torch_dtype=real_torch.bfloat16).cuda(hidx).eval()
with real_torch.no_grad():
    hf_out = hf(input_ids=pids_hf, use_cache=False).logits
    hf_greedy = hf.generate(pids_hf, max_new_tokens=NEW, do_sample=False)'''

if sys.argv[1] == "restore":
    shutil.copyfile(P + ".bak-hfdev", P)
    print("restored from backup")
else:
    shutil.copyfile(P, P + ".bak-hfdev")
    src = open(P).read()
    if "HF_DEV" in src:
        print("already patched")
        sys.exit(0)
    if OLD not in src:
        print("PATCH FAILED: HF block not found")
        sys.exit(2)
    open(P, "w").writelines(src.replace(OLD, NEW))
    print("patched: HF reference on second card")
