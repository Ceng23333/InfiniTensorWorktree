#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/context"
base=dl-vllm-v0.21.0-docker-image:MR-4.1.2-202606032315-ubuntu22.04-x86_64-20260603
expected=sha256:434bf325000a158f56843d029f27672d0eeb85cfde86490368922b51484f3bcc
image=infinistack:0.0.1a0-qy-c610-4.3.0
if [[ "$(docker image inspect "$base" -f '{{.Id}}')" != "$expected" ]]; then
    echo "Load the pinned Denglin base image and check its tag and ID." >&2
    exit 1
fi
sha256sum -c SHA256SUMS
wheels=(*.whl)
[[ ${#wheels[@]} == 2 ]] || { echo 'Expected exactly two wheels' >&2; exit 1; }
docker build --network=none --pull=false -t "$image" .
docker image inspect "$image" --format '{{.Id}}'
