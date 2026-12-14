#!/bin/bash
# M1 step 3: i128-output bench (P64, 128-in/128-out, ignore-eos). Arg: run1|run2
set -e
RUN=${1:?usage: bench-m1.sh run1|run2}
FX=/home/admin01/workspace_c610/shim-freeze-20261214
mkdir -p $FX/artifacts/c610/minicpm5/m1
sudo -n docker exec \
  -e API_PORT=18190 -e SERVED_MODEL_NAME=MiniCPM5-16A3 \
  -e PARALLEL=64 -e NUMBER=64 \
  -e PROMPT_TOKENS=128 -e OUTPUT_TOKENS=128 \
  -e TOKENIZER_PATH=/models/minicpm5.16a3.v0314 \
  -e OUT_JSON=/fx/artifacts/c610/minicpm5/m1/bench-$RUN.json \
  c610-m1-vllm bash -lc "source /usr/local/dlgpu/sdk/env.sh; cd /fx && python3 client_bench.py"
