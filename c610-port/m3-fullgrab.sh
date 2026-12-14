#!/bin/bash
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_boot.log
grep "M3DBG2] FULL" $L | awk "!seen[\$0]++" | head -30
