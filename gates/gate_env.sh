# Runtime env for the reconstructed worktree on tj-189 (x86_64, hpcc 3.9.0.31, torch 2.10.0+mars3.9.0.8)
export INFINI_ROOT=/root/zenghua/qwen3-transfer/worktree/build/prefix
export LD_LIBRARY_PATH=$INFINI_ROOT/lib:/root/zenghua/qwen3-transfer/worktree/InfiniLM/python/infinicore/lib:/root/zenghua/qwen3-transfer/worktree/InfiniLM/python/infinilm/lib:/opt/hpcc/lib:/opt/hpcc/ompi/lib:/opt/conda/lib
export PYTHONPATH=/root/zenghua/qwen3-transfer/worktree/InfiniLM/python
export HPCC_PATH=/opt/hpcc INFINI_V1_SCHEDULER=1
export MODEL=/private/zenghua/Qwen3-30B-A3B-Instruct-2507
export PY=/opt/conda/bin/python
