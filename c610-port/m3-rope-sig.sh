#!/bin/bash
sudo -n docker exec c610-m3-boot bash -c '
python3 - <<PYEOF
import json, inspect, torch
cfg = json.load(open("/models/minicpm5.16a3.v0314-st/config.json"))
rp = cfg.get("rope_scaling")
print("rope_theta:", cfg.get("rope_theta"))
from vllm.model_executor.layers.rotary_embedding import get_rope
print("SIG:", inspect.signature(get_rope))
PYEOF
'
