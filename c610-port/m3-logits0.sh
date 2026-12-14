#!/bin/bash
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_boot.log
grep "logits.0" $L | head -1
grep "ids\[" $L | head -1 | head -c 220
echo
