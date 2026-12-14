#!/bin/bash
# Recipe B measured observe: leg_stream_probe against the HF-bound instance.
set -e
sudo -n docker exec c610-recipeb-hf bash -lc "source /usr/local/dlgpu/sdk/env.sh; cd /fx/tree && python3 tests/leg_stream_probe.py --port 8895 --model qwen3-8b --leg gb_shim_hf_c610 --dataset /fx/evaldata/gsm8k200/default_test.jsonl --max-tokens 128 --limit 10 --warmup 1"
