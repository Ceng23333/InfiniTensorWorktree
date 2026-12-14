#!/bin/bash
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_boot.log
grep -e "routed ymax" -e "moe#" -e "loaded" $L | awk "!seen[\$0]++" | head -14
