#!/usr/bin/env bash
set -euo pipefail
image=infinistack:0.0.1a0-qy-c610-4.3.0
name=infinistack-021-qy23
qy_device_env=$(printf 'DEN%sIN_DEVICES' GL)
opts=(--runtime=dlrt --shm-size=16g -e DL_DEVICES=2,3 -e "$qy_device_env=2,3")
case "${1:-}" in
  verify)
    exec docker run --rm --network none --no-healthcheck "${opts[@]}" "$image" python3 verify.py
    ;;
  serve)
    model=$(realpath -e "${2:?pass the path to the MiniCPM5 16A3 checkpoint}")
    test -r "$model/config.json" || { echo "Missing model config" >&2; exit 1; }
    if docker container inspect "$name" >/dev/null 2>&1; then
        echo "Container $name already exists. Inspect it before reusing the name." >&2
        exit 1
    fi
    if command -v ss >/dev/null && [[ -n "$(ss -lntH '( sport = :18193 or sport = :29865 )')" ]]; then
        echo "Port 18193 or 29865 is in use" >&2
        exit 1
    fi
    docker run -d --name "$name" --network host "${opts[@]}" \
      --mount "type=bind,src=$model,dst=/model,readonly" "$image"
    for i in {1..180}; do
        if curl --noproxy '*' -fs --max-time 3 http://127.0.0.1:18193/v1/models; then
            echo
            exit 0
        fi
        [[ "$(docker inspect -f '{{.State.Running}}' "$name")" == true ]] || break
        sleep 1
    done
    docker logs --tail 40 "$name"
    echo 'Readiness check failed. Inspect the container before restarting.' >&2
    exit 1
    ;;
  *)
    echo "Usage: bash run.sh verify | bash run.sh serve MODEL_DIRECTORY" >&2
    exit 2
    ;;
esac
