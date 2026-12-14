#!/bin/bash
sudo -n docker start c610-m3-oracle >/dev/null 2>&1 || true
sleep 10
sudo -n docker cp /tmp/r1/m3-hfstep.py c610-m3-oracle:/tmp/m3_hfstep.py
sudo -n docker exec c610-m3-oracle python3 /tmp/m3_hfstep.py > /tmp/r1/hfstep.out 2>&1
echo "exit=$?"
grep -e HFSTEP /tmp/r1/hfstep.out | head -34
