#!/usr/bin/env bash
# Re-run the bakeoff: the grid, then the finalists. Extra arguments go to run_bakeoff.py;
# --only finalists redoes just the finalists from an existing grid.csv.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://mirrors.aliyun.com/pypi/simple/}"
uv run --no-project --python 3.13 --with-requirements "$root/experiments/requirements-experiment.txt" \
  python -I -X utf8 "$root/experiments/run_bakeoff.py" \
  --data "$root/training_news-sentiment.xlsx" --out "$root/experiments/results" "$@"
