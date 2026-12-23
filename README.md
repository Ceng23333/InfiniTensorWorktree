# MiniCPM5 16A3 on QY c610

This tag pins the current-main InfiniLM port with paged KV cache, chunked prefill and continuous batching on two QY GPUs. Both [InfiniLM](InfiniLM) and [InfiniCore](InfiniCore) contain the complete tracked QY changes. InfiniCore includes InfiniRT, InfiniOps and InfiniCCL. The local development commit IDs in [MANIFEST](MANIFEST) identify provenance. The two Git tree IDs identify the actual source delivered here.

## Verify and build

```bash
git clone --depth 1 --branch v2026.12.23-minicpm5-16a3-qy-main-paged-c610 https://github.com/Ceng23333/InfiniTensorWorktree.git
cd InfiniTensorWorktree
. ./MANIFEST
test "$(git rev-parse HEAD:InfiniLM)" = "$IL_TREE"
test "$(git rev-parse HEAD:InfiniCore)" = "$IC_TREE"
git submodule update --init InfiniLM/third_party/json InfiniLM/third_party/spdlog
```

Follow the [QY build instructions](InfiniLM/backends/qy/README.md) with the sibling directories mounted at `/work/InfiniLM` and `/work/InfiniCore`. Use the patched sibling InfiniCore for this build. The nested InfiniLM gitlink records its upstream base. Use a fresh private install prefix, the QY SDK image in MANIFEST and physical GPUs 2 and 3 only.

## Wheel

The wheel uses CPython 3.12 and the image's vendor PyTorch, FlashAttention and vLLM builds. The Python import remains `infinilm`. The separately built wheel is identified by SHA-256 in MANIFEST. To repackage the validated binaries, mount the built InfiniLM at `/work/InfiniLM` and its private prefix at `/work/infini-root-qy`. Copy `packaging/build_wheel.py` and `packaging/native.sha256` to a clean directory. Under its `source/` directory place the clean InfiniLM `python/`, `backends/qy/` and `pyproject.toml`. Run `python3 build_wheel.py` there. The packaging script checks the six native binary hashes. A fresh native compilation may produce different hashes.

## Validation scope

The c610 source run completed 105 cases with four clients at 15.83 aggregate output tokens/s. All 105 final answers matched serial QY. This measures reproducibility against the serial run. The installed wheel passed five scheduler and batching checks. Seven staggered concurrent prompts matched serial responses and token counts on the validated wheel payload. The subsequent project URL correction changed only METADATA and RECORD.
