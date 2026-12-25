# Qwen4-35B-A3B on Mars X203 (metax-152)

This release pins upstream InfiniTensor InfiniLM branch `mars-qwen4-adapt` at
`29c94235` (base `64d89f04`, perf/qwen4-decode lineage) with InfiniCore
`07df2273`, InfiniRT `d648fe26`, InfiniCCL `9d27064f` (WITH_MARS + WITH_HCCL)
and InfiniOps `2661d919` (Qwen4 bf16 operators,
`infiniops_ops_mars_qwen4_bf16.json`). All sources come from the v3.1
reproduction snapshot; the build and validation ran on metax-152
(8x Mars X203, HPCC 3.9.0.31, driver 3.10.14) inside the vanilla
`vllm-mars:0.30.0-hpcc.ai3.9.0.100-torch2.10-py310-ubuntu24.04-amd64` image
(digest `4d5138df…`). The [manifest](MANIFEST) records the component commits,
image IDs and the wheel checksum.

## Deploy from the committed image

[Serve Qwen4-35B-A3B on Mars X203](deploy/qwen4-mars-x203/README.md) from the
committed image `qwen4-infinilm-mars:0.0.1a0-qwen4.marsx203.29c9423-metax152`
with `--restart always`. The guide covers wheel rebuild, image baking, NPU
isolation (TP4 on cards 0–3 via `HPCC_VISIBLE_DEVICES`), startup and
generation checks.

## Wheel

The wheel `infinistack-0.0.1a0+qwen4.marsx203.29c9423-cp310-cp310-linux_x86_64`
uses CPython 3.10, identified by SHA-256 in MANIFEST. The Python import remains
`infinilm`. It carries the five validated native binaries: `_infinilm`,
`libinfinilm_runtime`, `libinfinirt`, `libinfiniccl`, `libinfiniops` (the Mars
vendor runtime under `/opt/hpcc` stays in the image). To repackage, mount the
built InfiniLM artifacts at `/work/InfiniLM`, copy
[packaging/build_wheel_mars.py](packaging/build_wheel_mars.py) and
[packaging/native.sha256](packaging/native.sha256) beside a `source/` directory
holding the clean pinned InfiniLM `python/`, `pyproject.toml` and a
`README_WHEEL.md`, then run `python3 build_wheel_mars.py`.

## Validation record (2026-12-25, metax-152, cards 0–3, TP4)

- Wheel import in a fresh vanilla container: `import infinilm, _infinilm, janus` OK.
- Wheel-installed server: smoke text `巴黎` stop, image `蓝色` stop, `红色` stop.
- Committed-image deployment (`--restart always`): `/health` healthy, same
  three smoke checks pass, `restart-policy=always` verified.
