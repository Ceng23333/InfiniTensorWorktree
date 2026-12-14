#!/bin/bash
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_boot.log
grep "dlayer" $L | grep "layers.6" | head -2
grep "dlayer" $L | grep "layers.4" | head -2
grep "dlayer" $L | grep "layers.5" | head -2
