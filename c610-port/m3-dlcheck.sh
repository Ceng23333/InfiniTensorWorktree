#!/bin/bash
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_boot.log
grep "dlayer" $L | awk "!seen[\$0]++" | head -14
