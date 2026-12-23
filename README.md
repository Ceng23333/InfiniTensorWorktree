# MiniCPM5 16A3 on QY c610

This release pins InfiniLM and InfiniCore as Git submodules. InfiniCore pins InfiniRT, InfiniOps and InfiniCCL. InfiniLM's nested InfiniCore points to the same commit as the sibling checkout. The [manifest](MANIFEST) records the component commits and trees, the base image and the wheel checksum.

## Deploy from the wheel

[Serve MiniCPM5 16A3 v0314 on c610](deploy/minicpm5-16a3-v0314/README.md) with the stock vLLM 0.21.0 image and QY SDK. The guide covers the SafeTensors checkpoint, offline wheel installation, GPU isolation, startup and generation checks. The wheel deployment needs no submodule checkout.

## Clone and verify

```bash
git clone --branch v2026.12.23-minicpm5-16a3-qy-main-paged-c610 --depth 1 \
  --recurse-submodules --shallow-submodules --jobs 4 \
  https://github.com/Ceng23333/InfiniTensorWorktree.git
cd InfiniTensorWorktree
bash verify-pins.sh
```

Use Git for the checkout. GitHub source archives omit submodule contents. InfiniOps keeps the upstream `update = none` setting for the optional CANN ops-transformer dependency. Its commit stays pinned and QY uses the default skip.

If your checkout has the earlier vendored tag, keep local edits in that directory and clone to a new directory. To update an existing clean Git clone, fetch the replacement tag explicitly before initializing its submodules.

```bash
tag=v2026.12.23-minicpm5-16a3-qy-main-paged-c610
git fetch origin "+refs/tags/$tag:refs/tags/$tag"
git switch --detach "$tag"
git submodule sync --recursive
git submodule update --init --recursive --depth 1 --jobs 4
bash verify-pins.sh
```

## Build

Follow the [QY build instructions](https://github.com/Ceng23333/InfiniLM/blob/79ecc596e88bd1409c66863092f12ed37f029c42/backends/qy/README.md) with the sibling directories mounted at `/work/InfiniLM` and `/work/InfiniCore`. Use a fresh private installation prefix, the QY SDK image recorded in MANIFEST and physical GPUs 2 and 3 only. The QY source files match the previously validated snapshot. The packaging script and wheel checksum are unchanged.

## Wheel

The wheel uses CPython 3.12 and the image's vendor PyTorch, FlashAttention and vLLM builds. The Python import remains `infinilm`. The separately built wheel is identified by SHA-256 in MANIFEST. To repackage the validated binaries, mount the built InfiniLM at `/work/InfiniLM` and its private prefix at `/work/infini-root-qy`. Copy `packaging/build_wheel.py` and `packaging/native.sha256` to a clean directory. Under its `source/` directory place the clean InfiniLM `python/`, `backends/qy/` and `pyproject.toml`. Run `python3 build_wheel.py` there. The packaging script checks the six native binary hashes. A fresh native compilation may produce different hashes.

## Validation scope

The c610 source run completed 105 cases with four clients at 15.83 aggregate output tokens/s. All 105 final answers matched serial QY. This measures reproducibility against the serial run. The installed wheel passed five scheduler and batching checks. Seven staggered concurrent prompts matched serial responses and token counts on the validated wheel payload. The subsequent project URL correction changed only METADATA and RECORD.
