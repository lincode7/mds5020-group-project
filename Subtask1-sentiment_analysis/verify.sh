#!/usr/bin/env bash
# Verify a built Sentiment Image the way the course grades it, and keep the records.
#
#   bash verify.sh [image]        image defaults to sentiment-image:dev
#
# Each step writes into verification/. In order: the image's size; the tests, run inside
# the container; the Replay Set timed from inside a container started with --memory=900m
# --network none, on one connection and then on a connection per request, which is as close
# as this machine gets to the grader's harness; the memory before and after; the same under a
# read-only root; the Replay Set from the host through a published port, which is what
# Docker Desktop adds on top and is not a graded condition; and two retrainings in fresh
# containers, against each other and against the shipped Artifact.
#
# Latency readings need an idle machine: the script waits for the CPU load to fall to 25%
# before it times anything. It needs Docker running, and the training xlsx next to it.
set -euo pipefail

root="$(cd "$(dirname "$0")" && pwd)"
image="${1:-sentiment-image:dev}"
out="$root/verification"
name=sentiment-verify
# Docker's own paths (/app, /out) must reach it untouched under Git Bash for Windows.
export MSYS_NO_PATHCONV=1
mkdir -p "$out"
scratch="$(mktemp -d)"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true; rm -rf "$scratch"' EXIT

native() {  # a bind-mount source has to be a path the daemon understands
  if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else echo "$1"; fi
}

inside() {  # inside <docker run flags>: a fresh container, waited for until it listens
  docker rm -f "$name" >/dev/null 2>&1 || true
  local started; started=$(date +%s.%N)
  docker run -d --name "$name" "$@" "$image" >/dev/null
  for _ in $(seq 1 240); do
    if docker logs "$name" 2>&1 | grep -q "Application startup complete"; then
      awk "BEGIN{printf \"%.1f\", $(date +%s.%N) - $started}"
      return 0
    fi
    if [ "$(docker inspect -f '{{.State.Running}}' "$name")" != "true" ]; then break; fi
    sleep 0.25
  done
  echo "the service did not start:" >&2
  docker logs "$name" 2>&1 | tail -n 25 >&2
  return 1
}

bench_in() {  # bench_in <record> <connection> [harness options]: timed from inside the container
  docker exec "$name" python -I -X utf8 sentiment/harness.py bench \
    --url http://127.0.0.1:5020 --replay tests/replay_set.json --connection "$2" "${@:3}" > "$out/$1"
}

memory_now() {  # memory_now <record> <label>: what docker stats shows, next to the cgroup's counters
  docker stats --no-stream --format "docker stats, $2: {{.MemUsage}}" "$name"
  docker exec "$name" python -I -X utf8 sentiment/harness.py memory > "$out/$1"
}

python_on_host() {  # the harness needs only the standard library
  if python -c 'import sys; sys.exit(sys.version_info < (3, 9))' >/dev/null 2>&1; then
    python -I -X utf8 "$@"
  else
    uv run --no-project --python 3.13 python -I -X utf8 "$@"
  fi
}

cpu_load() {  # overall CPU load in percent, or nothing where it cannot be read
  if command -v powershell >/dev/null 2>&1; then
    powershell -NoProfile -Command "(Get-CimInstance Win32_Processor).LoadPercentage" | tr -d '\r\n'
  else
    awk '{ printf "%d", 100 * $1 / '"$(nproc)"' }' /proc/loadavg
  fi
}

wait_for_quiet() {
  local deadline=$((SECONDS + 600)) load
  while :; do
    load="$(cpu_load)"
    [ -z "$load" ] && return 0
    if [ "$load" -le 25 ]; then echo "CPU load ${load}%"; return 0; fi
    if [ "$SECONDS" -gt "$deadline" ]; then echo "CPU load still ${load}%, timing anyway"; return 0; fi
    echo "CPU load ${load}%, waiting for it to fall to 25%"
    sleep 15
  done
}

wait_for_quiet

echo "== image"
{
  echo "uncompressed, as docker images shows it: $(docker images --format '{{.Size}}' "$image")"
  echo "compressed, which is what docker image inspect reports as .Size here: $(docker image inspect --format '{{.Size}}' "$image") bytes"
} | tee "$out/image.txt"

echo "== under the course's limits, timed from inside the container: --memory=900m --network none"
echo "seconds until listening: $(inside --memory=900m --network none)" | tee "$out/startup.txt"
memory_now memory_before_any_request.json "before any request"
# Timed first, while the harness inside the container is the standard library alone, so that
# the memory readings are the service's own; the Pipeline is loaded for the check after them.
bench_in bench_in_container_keep_alive.json keep-alive
memory_now memory_after_replay.json "after the Replay Set"
bench_in answers_vs_pipeline.json keep-alive --compare-in-process

echo "-- tests, inside the container"
docker exec "$name" python -I -X utf8 -m unittest discover -s tests -t /app -v > "$out/tests_in_container.txt" 2>&1 \
  || { tail -n 40 "$out/tests_in_container.txt"; exit 1; }
tail -n 4 "$out/tests_in_container.txt"

echo "== a connection per request, timed from inside the container"
inside --memory=900m --network none > "$out/startup_fresh.txt"
bench_in bench_in_container_fresh.json fresh

echo "== read-only root filesystem"
echo "seconds until listening: $(inside --read-only --memory=900m --network none)" | tee "$out/startup_read_only.txt"
bench_in bench_read_only.json keep-alive --limit 200

echo "== from the host, through a published port"
inside -p 127.0.0.1::5020 --memory=900m > "$out/startup_published_port.txt"
port="$(docker port "$name" 5020/tcp | head -n 1 | sed 's/.*://')"
python_on_host sentiment/harness.py bench --url "http://127.0.0.1:$port" \
  --replay tests/replay_set.json --connection keep-alive > "$out/bench_from_host.json"
python_on_host sentiment/harness.py bench --url "http://127.0.0.1:$port" \
  --replay tests/replay_set.json --connection fresh > "$out/bench_from_host_fresh.json"
docker rm -f "$name" >/dev/null

echo "== retraining, twice, in fresh containers"
mkdir -p "$scratch/run1" "$scratch/run2"
for run in 1 2; do
  docker run --rm -v "$(native "$root/training_news-sentiment.xlsx"):/data/input.xlsx:ro" \
    -v "$(native "$scratch/run$run"):/out" "$image" \
    python -I -X utf8 sentiment/train.py --data /data/input.xlsx --out /out 2>&1 | tail -n 2
done
compare() {  # compare <record> <a> <b>
  docker run --rm -v "$(native "$scratch"):/scratch:ro" -v "$(native "$root/artifacts"):/shipped:ro" "$image" \
    python -I -X utf8 sentiment/harness.py compare --texts tests/replay_set.json --a "$2" --b "$3" > "$out/$1"
}
compare retrain_run1_vs_run2.json /scratch/run1/sentiment_pipeline.pkl /scratch/run2/sentiment_pipeline.pkl
compare retrain_vs_shipped.json /shipped/sentiment_pipeline.pkl /scratch/run1/sentiment_pipeline.pkl
cp "$scratch/run1/cv_results.json" "$out/retrain_cv_results.json"

echo "== records are in $out"
