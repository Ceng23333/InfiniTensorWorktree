"""FIX — support single-file checkpoints (Qwen3-0.6B ships model.safetensors
without a sharded index). Falls back to the single shard list when
model.safetensors.index.json is absent. Applies to g_m4_replay_decode.py and
gate_a_entry_v3.py. Backups *.bak-singlefile."""
import shutil

V = "/private/zenghua/worktrees-xstream-20261207/shim-v3/tests/"

FIXES = {
    V + "g_m4_replay_decode.py": (
        'shards = sorted(set(json.load(open(f"{MODEL_DIR}/model.safetensors.index.json"))["weight_map"].values()))',
        '''if os.path.exists(f"{MODEL_DIR}/model.safetensors.index.json"):
    shards = sorted(set(json.load(open(f"{MODEL_DIR}/model.safetensors.index.json"))["weight_map"].values()))
else:
    shards = [os.path.join(MODEL_DIR, "model.safetensors")]''',
    ),
    V + "gate_a_entry_v3.py": (
        'shards = sorted(set(json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"].values()))',
        '''if os.path.exists(os.path.join(MODEL_DIR, "model.safetensors.index.json")):
    shards = sorted(set(json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"].values()))
else:
    shards = [os.path.join(MODEL_DIR, "model.safetensors")]''',
    ),
}

for path, (old, new) in FIXES.items():
    bak = path + ".bak-singlefile"
    shutil.copyfile(path, bak)
    src = open(path).read()
    if "model.safetensors.index.json" not in src:
        print(f"{path}: already patched")
        continue
    if old not in src:
        print(f"PATCH FAILED for {path}")
        sys.exit(2)
    open(path, "w").writelines(src.replace(old, new))
    print(f"patched: {path}")
