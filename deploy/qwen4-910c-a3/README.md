# Qwen4-35B-A3B · Ascend 910C · wheel deployment and reproduce

2026-12-24 ｜ node23 (172.22.162.23, user zenghua), 640-core openEuler 22.03
host, Ascend 910C (driver 25.5.5, SoC Ascend910_9362). Validated on logical
NPUs 10–13 (TP4). Everything below runs as root inside the container.

## 1. Locks (see ../MANIFEST)

| Component | Commit |
|---|---|
| InfiniLM | c3b1e5038df16e9086cf14d158bba151ea35d09d |
| InfiniCore | af7840005d94bfb9148e9292e1950bd18649d1d2 |
| InfiniRT | bfe58cd11a8347584b022463a77404a712ee2e2d |
| InfiniOps | f6504947c225213df795ad36a34bacc923943c0f |
| InfiniCCL | eed517b0a60d820984cdec86773742364665c4d9 |
| ops-transformer | e1e99f4832cf10d9af870d29ee4135f2e749f898 (InfiniOps submodule) |
| Build image | quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3 `c2e4c4ea6580` |
| Wheel | infinistack-0.0.1a0+qwen4.910c.c3b1e50-cp312-cp312-linux_aarch64.whl |
| Wheel SHA-256 | 70a190f333ed8b94f5986405f6dd0f9475c506a8ca91d0f7bf3f3a3a4a3e23d3 |

CANN floor: **9.3.0.P253**. Vanilla `v0.30.0.post2-a3` ships CANN 9.2.1 and
cannot load the build (no `aclnnTextGatedResidual*` provider). FLA floor:
`flash-linear-attention-npu-a3 26.11.0.dev20261126` — 26.9.1 fails GDN
prepare with ACL status 161002.

## 2. Wheel deployment on the vanilla image (validated)

Assumes on the host: `~/q4-910c-wheel/<wheel>`, CANN 9.3 runtime tree at
`~/q4-cann93/{cann-9.3.0.P253,nnal}` (copy from the a3 image:
`docker exec codex-infini-qwen4 tar -cf - -C /usr/local/Ascend cann-9.3.0.P253 nnal`),
and validated FLA at `~/q4-fla2611/sp` (copy `fla_npu*`, `flash_attn_npu*`,
`flash_linear_attention_npu_a3-26.11.0.dev20261126+*.dist-info` from the a3
image's site-packages). Model at `/data-aisoft/mechdancer/models/Qwen4-35B-A3B`.

```bash
docker rm -f codex-infini-qwen4-vanilla 2>/dev/null || true
docker run -d --name codex-infini-qwen4-vanilla \
  --privileged --network host --ipc host \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /data-aisoft:/data-aisoft \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v "$HOME/q4-910c-wheel:/wheel:ro" \
  -v "$HOME/q4-repro-c3b1e50:/scripts:ro" \
  -v "$HOME/q4-cann93/cann-9.3.0.P253:/opt/cann93:ro" \
  -v "$HOME/q4-cann93/nnal:/opt/nnal93:ro" \
  -v "$HOME/q4-fla2611/sp:/fla2611:ro" \
  -w /workspace \
  quay.io/ascend/vllm-ascend:v0.30.0.post2-a3 sleep infinity
```

Install and validate the wheel (checksum first):

```bash
sha256sum /wheel/infinistack-0.0.1a0+qwen4.910c.c3b1e50-cp312-cp312-linux_aarch64.whl
# 70a190f333ed8b94f5986405f6dd0f9475c506a8ca91d0f7bf3f3a3a4a3e23d3
pip install --no-deps --no-index /wheel/infinistack-0.0.1a0+qwen4.910c.c3b1e50-cp312-cp312-linux_aarch64.whl
pip install janus==2.1.1 xxhash==4.1.0
SP=$(python -c "import sysconfig;print(sysconfig.get_path('purelib'))")
for d in fla_npu fla_npu_opp_env.pth fla_npu_opp_env.py fla_npu_opp_manage.py \
         fla_npu_wheel_overlay.py flash_attn_npu flash_attn_npu-0.6.0.dist-info \
         flash_attn_npu_3 flash_attn_npu_4 \
         flash_linear_attention_npu_a3-26.11.0.dev20261126+7b0b1b7.dist-info; do
  rm -rf "$SP/$d"; cp -r "/fla2611/$d" "$SP/$d"
done
rm -rf "$SP"/flash_linear_attention_npu_a3-26.9.1*
```

Environment (the CANN 9.3 `set_env.sh` hardcodes `/usr/local/Ascend` paths,
so set the library paths manually against the `/opt` mounts):

```bash
SP=$(python -c "import sysconfig;print(sysconfig.get_path('purelib'))")
IL="$SP/infinilm"
export LD_LIBRARY_PATH="$IL/_lib:/opt/cann93/lib64:/opt/cann93/lib64/plugin/opskernel:/opt/cann93/lib64/plugin/nnengine:/opt/cann93/opp/built-in/op_impl/ai_core/tbe/op_tiling:$SP/torch/lib:$SP/torch_npu/lib:/opt/nnal93/atb/latest/atb/cxx_abi_1/lib:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver"
export ASCEND_TOOLKIT_HOME=/opt/cann93
export ASCEND_RT_VISIBLE_DEVICES=10,11,12,13
export ASCEND_CUSTOM_OPP_PATH=$SP/fla_npu/opp/vendors/fla_npu_transformer
export INFINIOPS_FLA_OP_API=$ASCEND_CUSTOM_OPP_PATH/op_api/lib/libcust_opapi.so
export INFINIOPS_ASCEND_GDN_DECODE_SCAN=1 INFINILM_QWEN4_SINGLE_GRAPH=1
export INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST=512
export INFINILM_MAX_STEP_BATCH_SIZE=4 INFINILM_GRAPH_BATCH_SIZES=1,2,3,4
export INFINILM_QWEN4_CHUNK_IMAGES=1 INFINILM_QWEN4_MAX_PIXELS=393216
export INFINILM_MAX_NUM_BATCHED_TOKENS=8192 INFINILM_SERVER_REQUEST_TIMEOUT=7200
export HCCL_IF_IP=192.168.100.36
export FLA_NPU_DISABLE_PTH=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
```

Start the server (port 18050 here; check `npu-smi info` for free devices and
set `ASCEND_RT_VISIBLE_DEVICES` accordingly):

```bash
mkdir -p /workspace/vanilla-smoke && cd /workspace/vanilla-smoke
nohup python -u "$IL/server/inference_server.py" \
  --model /data-aisoft/mechdancer/models/Qwen4-35B-A3B \
  --device ascend --backend cpp --tp 4 --ep 1 --moe-ep-backend disabled \
  --dtype bfloat16 --pre-transpose --enable-paged-attn --attn paged-attn \
  --enable-graph --disable-prefix-caching --max-batch-size 32 \
  --num-blocks 512 --block-size 256 --chunked-prefill-size 8192 \
  --tool-call-parser qwen3_coder --host 127.0.0.1 --port 18050 \
  > serve-18050.log 2>&1 &
curl -fsS http://127.0.0.1:18050/v1/models
Q4_PORT=18050 python /scripts/smoke.py
```

Validated output: `200 1.14 stop 北京…` and `200 0.69 stop 图片是蓝色的。`
Both requests must return HTTP 200 with `finish_reason == stop`.

## 3. Rebuild from source (reproduce the wheel)

Fetch the pinned sources (follow the Core pointer for CCL; do not follow the
same-named CCL branch). Upstream GitHub may be unreachable from the node —
clone through a mirror if needed and verify every HEAD:

```bash
check(){ test "$(git -C "$1" rev-parse HEAD)" = "$2" || { echo "mismatch $1"; exit 1; }; }
check .                                  c3b1e5038df16e9086cf14d158bba151ea35d09d
check third_party/InfiniCore             af7840005d94bfb9148e9292e1950bd18649d1d2
check third_party/InfiniCore/submodules/InfiniOps  f6504947c225213df795ad36a34bacc923943c0f
check third_party/InfiniCore/submodules/InfiniCCL  eed517b0a60d820984cdec86773742364665c4d9
check third_party/InfiniCore/submodules/InfiniRT   bfe58cd11a8347584b022463a77404a712ee2e2d
check third_party/InfiniCore/submodules/InfiniOps/third_party/ops-transformer e1e99f4832cf10d9af870d29ee4135f2e749f898
```

Inside the specialized image (`qwen4-35b-a3b-a3`), with `R` holding sibling
`InfiniLM-main` and `scripts` (build/lm/serve scripts), CANN 9.3.0.P253:

1. `build.sh`: CMake InfiniCCL (Ascend+HCCL) → install to `$R/InfiniCore`;
   CMake InfiniOps with `-DSOC_VERSION=Ascend910_9362`,
   `-DINFINI_OPS_OPS=.../infiniops_ops_ascend_qwen4_bf16.json`,
   `-DINFINI_RT_SOURCE_DIR=.../InfiniRT`, `-DINFINIOPS_FETCH_OPS_TRANSFORMER=OFF`;
   build `no_workspace_kernel_build`, then `ops`, then install.
2. `lm.sh`: xmake `_infinilm` (release, C++11 ABI 1), install
   `infinilm_runtime` + the extension; check `ldd` and import paths.
3. Wheel: mount the built tree at `/work/InfiniLM`, copy
   [packaging/build_wheel.py](../../packaging/build_wheel.py) and
   [packaging/native.sha256](../../packaging/native.sha256) beside
   `source/` (`python/` + `pyproject.toml` from the pinned InfiniLM), run
   `python3 build_wheel.py`, then `sha256sum dist/*.whl` and compare with the
   MANIFEST.

A fresh compilation may produce different native hashes; the validated wheel
is the one whose SHA-256 equals the MANIFEST value.

## 4. Validation record

| Test | Environment | Result |
|---|---|---|
| Smoke text (capital of China) | a3 image, source build | 200, 1.15 s, 北京, stop |
| Smoke image (blue PNG) | a3 image, source build | 200, 0.66 s, 蓝色, stop |
| Needle 8139 tokens | a3 image, 4096 blocks | 200, 3.82 s, matches 3, exact True |
| Needle 69947 tokens | a3 image, 4096 blocks | 200, 10.44 s, matches 3, exact True |
| Needle 1048011 tokens | a3 image, 4096 blocks | 200, 283.71 s, matches 3, exact True |
| Wheel install + import | vanilla v0.30.0.post2-a3 | OK, six native libs load |
| Smoke text/image | vanilla + CANN 9.3 volume | 200, 1.14 s / 0.69 s, stop |

Known negatives: vanilla image with only its CANN 9.2.1 cannot load
`libinfiniops.so`; FLA 26.9.1 crashes GDN prepare (ACL 161002). Both are
dependency-version issues, not wheel defects.
