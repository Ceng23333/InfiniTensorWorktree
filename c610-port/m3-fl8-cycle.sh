#!/bin/bash
# ARDBG cycle: boot with per-AR pre/post dumps, France probe, extract L1 ARs.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
bash $FX/m3-boot-dbg.sh
echo ---PROBE-FR---
bash $FX/m3-probe-fr.sh 2>&1 | grep -e COMPLETION
L=$FX/m3_boot.log
echo ---E3-MARKERS---
grep -n -e "M3SHD] e3" -e "L1 split" $L | head -6
echo ---ARDBG-FIRST-40-PER-RANK---
grep -n "ARDBG" $L | head -40
echo M3FL8-DONE
