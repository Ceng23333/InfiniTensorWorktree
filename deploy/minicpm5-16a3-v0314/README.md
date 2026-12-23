# Deploy MiniCPM5 16A3 v0314 on c610

Use the stock **vLLM 0.21.0 with the QY SDK** image and the InfiniStack wheel to serve `minicpm5.16a3.v0314` on physical QY GPUs **2 and 3**. InfiniLM runs the OpenAI-compatible server. It uses the vendor PyTorch, FlashAttention and vLLM kernels from the base image. The finished container needs just one read-only model mount. The wheel supplies all six Infini native libraries, so there is no runtime source checkout or shared `infini-root`.

## Choose the checkpoint

**`-st` means SafeTensors in this deployment.** It is a local directory suffix for the same MiniCPM5 16A3 v0314 weights. Use the indexed checkpoint for this [QY loader](https://github.com/Ceng23333/InfiniLM/blob/25cdd0605dfa3815b9cd8e6babb9520f0bb06fdf/python/infinilm/llm/model_runner/qy_minicpm.py).

| Name on c610 | What it contains |
|---|---|
| `minicpm5.16a3.v0314/` | Original PyTorch checkpoint in a single `pytorch_model.bin`. It lacks the index required by this loader. |
| `minicpm5.16a3.v0314-st/` | Deployment checkpoint with `model.safetensors.index.json`, eight SafeTensors shards, tokenizer files, chat template and config. |
| `minicpm5.16a3.v0314` | Model name sent in API requests. Keep the storage suffix out of requests. |

On c610, a CPU comparison of the original and sharded checkpoints verified all 13,269 tensor names, shapes, data types and raw values. The 13,242 BF16 and 27 FP32 tensors contain 30,005,121,920 bytes of data. All eight supporting files, including the config, tokenizer and chat template, are byte-identical. The conversion preserves precision and weights.

## Get the deployment files

A shallow clone is sufficient for the wheel path. The build scripts are in this tag. The vendor image, weights and wheels are supplied separately. Start from a new directory if you have an earlier checkout of this tag.

```bash
git clone --depth 1 --branch v2026.12.23-minicpm5-16a3-qy-main-paged-c610 \
  https://github.com/Ceng23333/InfiniTensorWorktree.git
cd InfiniTensorWorktree/deploy/minicpm5-16a3-v0314
```

Use Bash on Linux x86-64 with Docker, the QY driver and the `dlrt` runtime. The commands below use `sudo` for Docker access. Run them from this directory, in the same shell.

## Stage the two wheels

On c610 the verified files are already in the offline build directory. On a different host, set `WHEEL_DIR` to the directory containing your copies. The [release manifest](../../MANIFEST) pins InfiniStack and [SHA256SUMS](context/SHA256SUMS) pins both wheels.

```bash
WHEEL_DIR="$HOME/workspace_c610/infinistack-0.0.1a0-c610/context"
. ../../MANIFEST
cp "$WHEEL_DIR/$WHEEL" context/
cp "$WHEEL_DIR"/xxhash-4.1.0-cp312-cp312-manylinux2014_x86_64*.whl context/
(cd context && sha256sum -c SHA256SUMS)
```

If you have only the InfiniStack wheel, fetch the second wheel on a connected machine and transfer it into `context/` before checking the hashes. The base lacks `xxhash`.

```bash
python3 -m pip download --only-binary=:all: --no-deps --implementation cp \
  --python-version 312 --abi cp312 --platform manylinux2014_x86_64 \
  --dest context xxhash==4.1.0
```

## Build offline

```bash
BASE=dl-vllm-v0.21.0-docker-image:MR-4.1.2-202606032315-ubuntu22.04-x86_64-20260603
IMAGE=infinistack:0.0.1a0-qy-c610-4.3.0
sudo docker image inspect "$BASE" --format '{{.Id}}'
sudo docker info --format '{{json .Runtimes}}'
sudo bash build.sh
```

The expected base ID is `sha256:434bf325000a158f56843d029f27672d0eeb85cfde86490368922b51484f3bcc`. The vendor tag says MR-4.1.2 and the installed SDK reports **4.3.0**. If the image is missing, load the vendor archive with `sudo docker load -i /path/to/vendor-image.tar`. A generic CUDA vLLM image lacks the QY runtime and `_dl_C` extension.

[build.sh](build.sh) checks the base ID and both hashes, then runs an offline [Docker build](context/Dockerfile). The image installs both wheels with `--no-index --no-deps` and [checks](context/verify.py) the server dependencies and native library hashes. This preserves the vendor builds.

| Component | Required version |
|---|---|
| Python | CPython 3.12, Linux x86-64 |
| InfiniStack | `0.0.1a0+qy.c610.4.3.0` |
| vLLM | `0.21.0+cu117.dl19.sdk202606161052` |
| PyTorch | `2.9.1+dl22.sdk202603121743` |
| FlashAttention | `2.8.4+dl14.torch291.sdk202603121743` |

## Verify and start the service

Reserve GPUs 2 and 3 before running these commands. The tested host has 32 GiB per GPU. A paused container can still hold GPU memory. If an instance is running or paused, inspect it before starting another. The device filter controls visibility, not exclusivity.

```bash
NAME=infinistack-021-qy23
MODEL="$HOME/models/minicpm5.16a3.v0314-st"
dlsmi
sudo docker ps -a --filter "name=^/${NAME}$"
ss -lnt '( sport = :18193 or sport = :29865 )'
```

With both devices and ports free, check the wheel in a disposable container. It has networking disabled and no volumes. Expect `All six libraries loaded from the installed wheel`. The import is `infinilm`.

```bash
sudo bash run.sh verify
```

Start the [server](context/entrypoint.sh) with the checkpoint mounted read-only at `/model`. The launch script waits for the model endpoint. Docker health can briefly show `starting` until its next 30-second check.

```bash
sudo bash run.sh serve "$MODEL"
sudo docker inspect "$NAME" --format '{{.State.Health.Status}} {{json .Mounts}}'
curl --noproxy '*' -fsS http://127.0.0.1:18193/v1/models
```

[run.sh](run.sh) uses the `dlrt` runtime, 16 GiB of shared memory, host networking, `DL_DEVICES=2,3` and `the second device variable set to 2,3`. The entrypoint checks the visible device nodes and prepares the SDK shared memory alias inside the container. HTTP listens on loopback port 18193. Tensor parallel workers use port 29865.

| Serving option | Value |
|---|---|
| Execution | BF16, TP2, graph capture, greedy decoding |
| Continuous batching | Up to four sequences, mixed decode and 256-token prefill chunks |
| Paged KV cache | 512 blocks × 256 tokens shared across requests, 65,536 tokens per request, prefix caching disabled |
| Tool parser | `minicpm5` |

## Test generation

The model list may show `model` because of the mount path. Use the benchmark request name below. A successful request returns a nonempty `choices[0].message.content` and a positive completion token count.

```bash
curl --noproxy '*' -fsS --max-time 240 http://127.0.0.1:18193/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "minicpm5.16a3.v0314",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "temperature": 0,
    "max_tokens": 24,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

For an optional concurrency check on an idle server, fetch only the pinned InfiniLM submodule on the host. The [test](https://github.com/Ceng23333/InfiniLM/blob/25cdd0605dfa3815b9cd8e6babb9520f0bb06fdf/backends/qy/check_concurrency.py) compares seven serial responses with seven staggered responses across four clients. Expect seven `exact True` lines and a zero exit status.

```bash
git -C ../.. submodule update --init --depth 1 InfiniLM
LLM_BASE_URL=http://127.0.0.1:18193/v1 python3 ../../InfiniLM/backends/qy/check_concurrency.py
```

## Operations and troubleshooting

```bash
sudo docker logs --tail 100 "$NAME"
sudo docker inspect "$NAME" --format '{{.State.Status}} {{.State.Health.Status}} {{.Image}}'
# Stop this instance when finished
sudo docker stop -t 90 "$NAME"
```

Use `sudo docker start "$NAME"` to restart that stopped container with its original image and mount. For an upgrade, retain the previous image ID and logs, stop the old instance and rename it before starting the replacement. Keep the listener local and put authentication and request limits at the gateway for remote use.

| Symptom | Action |
|---|---|
| Image or wheel checksum fails | Check the exact vendor image ID and stage only the two wheels in [SHA256SUMS](context/SHA256SUMS). |
| Device guard fails | Check both device variables and the `dlrt` runtime. The container should see only physical GPU nodes 2 and 3. |
| Missing index or shard | Mount the `-st` directory itself. Check that all files named by `weight_map` exist and are readable inside the container. |
| Name or port in use | Inspect the existing container and host listeners. Do not interrupt an active or paused benchmark. |
| Server fails readiness | Inspect both worker logs, checkpoint permissions, free device memory and shared memory. |

The [Dockerfile](context/Dockerfile) records the original wheel source revision `c009576`. The later submodule layout preserves the same implementation. The c610 image passed the six-library check and the seven-prompt comparison. The 105-case result in the [repository README](../../README.md) came from the source deployment.
