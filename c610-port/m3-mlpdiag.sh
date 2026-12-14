#!/bin/bash
sudo -n docker exec c610-m3-boot bash -c '
grep -n -B1 -A3 "hidden_states = self.mlp(hidden_states)" /tmp/hfst/modeling_minicpm.py | head -16
'
