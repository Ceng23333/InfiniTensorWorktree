#!/bin/bash
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_oracle_serve.log
grep -e STOCKDBG -e ANCHOR $L | tail -34
