# Deploy Qwen4-35B-A3B on Mars X203 (metax-152) from the committed image

This guide deploys the wheel-validated infinilm server for Qwen4-35B-A3B as an
auto-restarting container on the Mars X203 host `metax-152` (172.22.163.152,
user `zenghua`). Everything below was executed and validated on 2026-12-25.

## Artifacts

- Wheel: `infinistack-0.0.1a0+qwen4.marsx203.29c9423-cp310-cp310-linux_x86_64.whl`
  (SHA-256 in [MANIFEST](../../MANIFEST)), built from pinned InfiniLM `29c94235`
  python sources plus five native binaries (`_infinilm`, `libinfinilm_runtime`,
  `libinfinirt`, `libinfiniccl`, `libinfiniops`) built with the v3.1 flow.
- Committed image: `qwen4-infinilm-mars:0.0.1a0-qwen4.marsx203.29c9423-metax152`
  (ID `ceba9c891cbf…`), i.e. the vanilla
  `vllm-mars:0.30.0-hpcc.ai3.9.0.100-torch2.10-py310-ubuntu24.04-amd64`
  (digest `4d5138df…`) after `pip install` of the wheel + `janus-2.0.0`, with
  `/usr/local/bin/start-infinilm.sh` as ENTRYPOINT.
- Model: Qwen4-35B-A3B BF16 at `/home/zenghua/models/Qwen4-35B-A3B`
  (rsync from `A100:/data-aisoft/mechdancer/models/Qwen4-35B-A3B`, verified
  against the v3.1 package's `Evidence/model.sha256`).

## Rebuild the wheel from scratch

Start from a vanilla image container (no repo checkout needed), with the built
InfiniLM tree and the pinned python sources staged as `/work/InfiniLM` and
`source/` beside [packaging/build_wheel_mars.py](../../packaging/build_wheel_mars.py):

```bash
docker run --rm -v $W:/build -v $W/worklm:/work/InfiniLM -w /build \
  --entrypoint /bin/bash \
  mx-devops-acr-cn-shanghai.cr.volces.com/pub-registry1/ai-release/hpcc/vllm-mars@sha256:4d5138df35d476bc1bc9be8962713c3eee6fcb64a9544a96cef39466e6d2dbb8 \
  -c '/opt/conda/bin/python build_wheel_mars.py'
```

The script verifies the five native hashes and the packed sources, then checks
the produced wheel's tag (`cp310-cp310-linux_x86_64`) and contents.

## Bake the image

```bash
docker run -d --name q4-wheel-validate ... # vanilla image, mount wheel dir
docker exec q4-wheel-validate bash -c \
  '/opt/conda/bin/python -m pip install --no-index --no-deps /wheels/dist/infinistack-*.whl /wheels/janus-2.0.0-py3-none-any.whl'
docker exec q4-wheel-validate bash -c 'cd /tmp && python -c "import infinilm, _infinilm, janus"'
# install /usr/local/bin/start-infinilm.sh (see repo), then:
docker commit --change 'ENTRYPOINT ["/usr/local/bin/start-infinilm.sh"]' \
  q4-wheel-validate qwen4-infinilm-mars:0.0.1a0-qwen4.marsx203.29c9423-metax152
```

## Deploy

```bash
docker run -d --name qwen4-infinilm-metax152 \
  --restart always \
  --network bridge --shm-size 8g --memory 92g --memory-swap 92g \
  -e HPCC_VISIBLE_DEVICES=0,1,2,3 \
  -e MODEL=/data-aisoft/mechdancer/models/Qwen4-35B-A3B \
  --device /dev/htcd --device /dev/dri \
  -v /home/zenghua/models/Qwen4-35B-A3B:/data-aisoft/mechdancer/models/Qwen4-35B-A3B:ro \
  --entrypoint /usr/local/bin/start-infinilm.sh \
  qwen4-infinilm-mars:0.0.1a0-qwen4.marsx203.29c9423-metax152
```

Device visibility is pinned with `HPCC_VISIBLE_DEVICES=0,1,2,3` both in the
environment and the entrypoint, so concurrent users on the 8-card host cannot
race for cards 4–7 and other jobs stay off cards 0–3. Only one TP4 service may
use cards 0–3 at a time; check `ht-smi` before manual restarts.

## Startup, health and acceptance

Startup (weights + graph capture) takes ~4–5 minutes. Then:

```bash
docker exec qwen4-infinilm-metax152 curl -fsS http://127.0.0.1:18252/health
# {"status":"healthy"}
docker exec qwen4-infinilm-metax152 curl -fsS http://127.0.0.1:18252/v1/models
```

Validated acceptance (2026-12-25, this deployment):

- text: `法国的首都是哪里？` → `巴黎`, finish `stop`
- image (blue): `这张图片是什么颜色？` → `蓝色`, finish `stop`
- image (red): → `红色`, finish `stop`

## Operations

- Logs: `docker logs qwen4-infinilm-metax152`
- Stop: `docker stop qwen4-infinilm-metax152` (restart policy restarts it only
  after daemon/crash events; use `docker update --restart=no` first if you want
  it to stay down)
- The API listens on the container bridge IP; publish or tunnel deliberately,
  do not expose the port to the public network.
