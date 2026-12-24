# Qwen4-35B-A3B on Ascend 910C (node23)

This release pins upstream InfiniTensor InfiniLM `codex/qwen4-ascend910c` at
`c3b1e503` and InfiniCore at `af784000` as Git submodules. InfiniCore pins
InfiniRT `bfe58cd1`, InfiniOps `f6504947` (Qwen4 bf16 operators, AscendC
kernel, `HcclGetRootInfo` TP4 init in InfiniCCL `eed517b0`). InfiniLM's nested
InfiniCore points to the same commit as the sibling checkout. The
[manifest](MANIFEST) records the component commits and trees, the build image
and the wheel checksum.

## Deploy from the wheel

[Serve Qwen4-35B-A3B on 910C](deploy/qwen4-910c-a3/README.md) with the
`quay.io/ascend/vllm-ascend` images. The guide covers the vanilla
`v0.30.0.post2-a3` image with the CANN 9.3 runtime volume and validated
flash-linear-attention overlay, the specialized `qwen4-35b-a3b-a3` image,
offline wheel installation, NPU isolation (TP4), startup and generation
checks. The wheel deployment needs no submodule checkout.

## Clone and verify

```bash
git clone --branch v2026.12.24-qwen4-35b-a3b-910c-c3b1e50a --depth 1 \
  --recurse-submodules --shallow-submodules --jobs 4 \
  https://github.com/Ceng23333/InfiniTensorWorktree.git
cd InfiniTensorWorktree
bash verify-pins.sh
```

Use Git for the checkout. GitHub source archives omit submodule contents.

## Build

Build inside image `c2e4c4ea6580` (quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3,
CANN 9.3.0.P253, torch_npu 2.10.0.post7, Python 3.12, aarch64). With the
pinned sources at `$R/InfiniLM-main` (InfiniCore inside
`third_party/InfiniCore`): build InfiniCCL with Ascend+HCCL into
`$R/InfiniCore`, then CMake InfiniOps with
`scripts/configs/infiniops_ops_ascend_qwen4_bf16.json` (targets
`no_workspace_kernel_build`, `ops`, install), then xmake `_infinilm`
(C++11 ABI 1) and install the Python extension. Follow
[the reproduce guide](deploy/qwen4-910c-a3/README.md) for the exact commands.

## Wheel

The wheel uses CPython 3.12 (`cp312-cp312-linux_aarch64`), identified by
SHA-256 in MANIFEST. The Python import remains `infinilm`. It carries the six
validated native binaries: `_infinilm`, `libinfinirt`, `libinfiniops`,
`libinfiniccl`, `libinfinilm_runtime`, `libascend_kernel`. To repackage,
mount the built InfiniLM at `/work/InfiniLM`, copy `packaging/build_wheel.py`
and `packaging/native.sha256` beside a `source/` directory holding the clean
InfiniLM `python/` and `pyproject.toml`, then run `python3 build_wheel.py`.
The script verifies the six native hashes and the packed sources.

## Validation record (2026-12-24, node23, NPU 10-13, TP4)

- Specialized image `qwen4-35b-a3b-a3`: smoke text 1.15 s "北京", image 0.66 s
  "蓝色", both HTTP 200 `stop`; 1M-context needle 8139/3.82 s, 69947/10.44 s,
  1048011/283.71 s — `matches 3`, `exact True`, device-graph decode, KV peak
  4064/4096 blocks.
- Vanilla `v0.30.0.post2-a3` + CANN 9.3 volume: wheel install (SHA verified),
  import OK, smoke text 1.14 s "北京", image 0.69 s "蓝色", HTTP 200 `stop`.
  Vanilla image CANN 9.2.1 alone cannot run the build: no provider of
  `aclnnTextGatedResidual*` exists in the image (hard CANN >= 9.3.0.P253
  floor). flash-linear-attention-npu-a3 must be the validated
  `26.11.0.dev20261126` build; 26.9.1 fails GDN prepare with ACL 161002.
