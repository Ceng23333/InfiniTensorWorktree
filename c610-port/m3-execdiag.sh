#!/bin/bash
sudo -n docker exec c610-m3-oracle python3 -c "print('EXEC-OK')"
echo "exit=$?"
sudo -n docker exec -i c610-m3-oracle python3 -c "print('EXECI-OK')"
echo "exit2=$?"
