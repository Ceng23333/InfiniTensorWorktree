#!/bin/bash
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_boot.log
grep -e "L1 split" -e "routed ymax" $L | awk "!seen[\$0]++" | head -4
grep "dlayer" $L | awk "!seen[\$0]++" | sed -n 3,4p
