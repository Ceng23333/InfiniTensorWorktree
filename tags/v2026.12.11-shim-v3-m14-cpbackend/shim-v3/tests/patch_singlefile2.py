"""FIX 2 — g_m4_replay_decode.py: store relative shard name in the
single-file fallback (loader prepends MODEL_DIR)."""
import shutil

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/tests/g_m4_replay_decode.py"
OLD = '    shards = [os.path.join(MODEL_DIR, "model.safetensors")]'
NEW = '    shards = ["model.safetensors"]'

shutil.copyfile(P, P + ".bak-singlefile2")
src = open(P).read()
if OLD in src:
    open(P, "w").writelines(src.replace(OLD, NEW))
    print("patched")
elif NEW in src:
    print("already patched")
else:
    print("PATCH FAILED")
    sys.exit(2)
