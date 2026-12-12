#!/usr/bin/env bash
# Throwaway helper: start a fresh container and wait until the service is listening.
#   fresh.sh <name> <image> [docker run flags...]   -> prints seconds until ready
set -euo pipefail
export MSYS_NO_PATHCONV=1
name="$1"; image="$2"; shift 2
docker rm -f "$name" >/dev/null 2>&1 || true
started=$(date +%s.%N)
docker run -d --name "$name" "$@" "$image" >/dev/null
for _ in $(seq 1 240); do
  if docker logs "$name" 2>&1 | grep -q "Application startup complete"; then
    awk "BEGIN{printf \"ready after %.1f s\n\", $(date +%s.%N) - $started}"
    exit 0
  fi
  if [ "$(docker inspect -f '{{.State.Running}}' "$name")" != "true" ]; then
    echo "container exited:"; docker logs "$name" 2>&1 | tail -n 25; exit 1
  fi
  sleep 0.25
done
echo "not ready in time:"; docker logs "$name" 2>&1 | tail -n 25; exit 1
