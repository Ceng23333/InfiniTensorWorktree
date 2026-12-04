# Runtime env for the reconstructed worktree on tj-189 (x86_64 pod, hpcc 3.9.0.31, torch 2.10.0+mars3.9.0.8, vllm 0.30).
# Sourced by every gates/*.sh. Host-direct (no docker). Must be safe in non-login shells (nohup/setsid).
export T=/root/zenghua/qwen3-transfer/worktree
export G=$T/gates
export L=$G/logs
export INFINI_ROOT=$T/build/prefix
# loader path: prefix + BOTH package lib dirs + hpcc + ompi (libmpi.so.40 lives under the versioned ompi dir) + conda
export LD_LIBRARY_PATH=$INFINI_ROOT/lib:$T/InfiniLM/python/infinicore/lib:$T/InfiniLM/python/infinilm/lib:/opt/hpcc/lib:/opt/hpcc/ompi/lib:/opt/hpcc-3.9.0/ompi/lib:/opt/conda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$T/InfiniLM/python${PYTHONPATH:+:$PYTHONPATH}
# vllm_mars 0.30 platform init calls torch's _find_cuda_home -> os.path.exists(HPCC_HOME): unset here outside the login shell.
export HPCC_HOME=/opt/hpcc HPCC_PATH=/opt/hpcc CUDA_HOME=/opt/hpcc CUDA_PATH=/opt/hpcc HCCL_HOME=/opt/hpcc
export INFINI_V1_SCHEDULER=1
# Model defaults are overridable (the 235B gate chain exports MODEL/MODEL_NAME/TOKENIZER_LOCAL before sourcing this).
export MODEL=${MODEL:-/private/zenghua/Qwen3-30B-A3B-Instruct-2507}
export MODEL_NAME=${MODEL_NAME:-Qwen3-30B-A3B-Instruct-2507}
export PY=/opt/conda/bin/python
export PATH=/opt/conda/bin:/private/shichengyu/tools/bin:$PATH
# caches on local disk, never on Lustre
export VLLM_CACHE_ROOT=/root/zenghua/.cache/vllm XDG_CACHE_HOME=/root/zenghua/.cache HF_HOME=/root/zenghua/.cache/hf TORCHINDUCTOR_CACHE_DIR=/root/zenghua/.cache/inductor TRITON_CACHE_DIR=/root/zenghua/.cache/triton
mkdir -p "$VLLM_CACHE_ROOT" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" 2>/dev/null
export TOKENIZER_LOCAL=${TOKENIZER_LOCAL:-/root/zenghua/tokenizer-qwen3-30b}
export AIPERF=/private/zenghua/tools/aiperf-0.13.0-cp312/bin/aiperf
export FACTS=/private/zenghua/facts

