# Deploy Qwen4-35B-A3B on Mars X203 aarch64 (metax-8) from the committed image

aarch64 companion of [the x86_64 metax-152 guide](../qwen4-mars-x203/README.md).
Same pinned sources (InfiniLM `29c94235` snapshot), rebuilt natively for aarch64
against hpcc 2.32.0.6 (the stack proven on this host by the running infinilm
Qwen3-32B TP4 service).

## What differs from metax-152

- aarch64: the x86_64 wheel/image cannot be reused; everything is rebuilt.
- Driver 2.14.6 / hpcc 2.32.0.6 (not 3.9): build and run containers must mount
  host `/opt/hpcc-2.32.0` over the image's `/opt/hpcc`.
- torch 2.4.0+mars2.32.0.3 (inside `hpcc-x201-pytorch:hc2.32.0.3-torch2.4-py310-centos9-arm64`).
- No xmake on aarch64 (pypi stub only, GitHub/Docker Hub unreachable): LM is
  built by [packaging/m8-lm/CMakeLists.txt](../../m8-lm/CMakeLists.txt.txt) which
  replicates the xmake.lua targets (ABI=0, `USE_INFINIRT_GRAPH`, rpath
  `$ORIGIN/infinilm/_lib`).
- `libhcdebuger.so` (hpcc 2.32.0.6) must initialize BEFORE infinilm loads or the
  process aborts with `std::bad_alloc` inside `hcRegistry()`; the committed image
  entrypoint sets `LD_PRELOAD=/opt/hpcc/lib/libhcdebuger.so.1.10`.

## Build

```bash
docker run -d --name q4-build-m8 \
  -v /opt/hpcc-2.32.0:/opt/hpcc:ro \
  -v /data/qwen4-m8/repro-mars-v3:/repro \
  --device /dev/htcd --device /dev/dri \
  --entrypoint /bin/bash hpcc-x201-pytorch:hc2.32.0.3-torch2.4-py310-centos9-arm64 -c 'sleep infinity'
# inside: pip install cmake==3.31.6 pybind11==3.1.0, then:
JOBS=8 bash build-m8.sh
```

Wheel: `packaging/build_wheel_m8.py` + `packaging/native.sha256` (5 natives).
Validated standalone install:

```
WHEEL IMPORT OK
device count (mars): 1
```

## Deploy

```bash
docker run -d --name qwen4-infinilm-metax8 \
  --restart always \
  -e HPCC_VISIBLE_DEVICES=0,1,2,3 \
  -e MODEL=/data/qwen4-m8/models/Qwen4-35B-A3B \
  --device /dev/htcd --device /dev/dri \
  -p 18253:18252 \
  -v /data/qwen4-m8/models/Qwen4-35B-A3B:/data/qwen4-m8/models/Qwen4-35B-A3B:ro \
  --entrypoint /usr/local/bin/start-infinilm.sh \
  qwen4-infinilm-mars:aarch64-0.0.1a0-qwen4.marsx203-metax8
```

Committed image: `qwen4-infinilm-mars:aarch64-0.0.1a0-qwen4.marsx203-metax8`
(ID in [MANIFEST](../../MANIFEST-m8)).

## Status at packaging time (2026-12-26)

Cards 0,1,2,4–7 were occupied by other users' workloads (incl. a Qwen3-32B TP4
infinilm service on 4–7); only card 3 was free. The container is deployed with
`--restart always` and keeps retrying; TP4 serving becomes healthy automatically
once three of the busy cards are released. Readiness check:

```bash
curl http://127.0.0.1:18253/health
# then smoke: 巴黎 / 蓝色 / 红色 with max_tokens>=128
```
