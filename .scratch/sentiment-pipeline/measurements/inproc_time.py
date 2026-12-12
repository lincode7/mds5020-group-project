"""Throwaway: time the Pipeline alone, one row per call, inside the container.

    docker exec -i <container> python -I -X utf8 - < inproc_time.py
"""

import json
import sys

sys.path.insert(0, "/app")  # -I leaves the working directory off sys.path
import resource
import time

import numpy as np
from threadpoolctl import threadpool_info

from sentiment.pipeline import answer, load_pipeline
from sentiment.text import _stem

with open("/replay/replay_set.json", encoding="utf-8") as handle:
    texts = json.load(handle)

print("thread pools:", sorted({(info["internal_api"], info["num_threads"]) for info in threadpool_info()}))
pipeline = load_pipeline()
for text in texts[:50]:
    answer(pipeline, text)
passes = []
for _ in range(5):
    seconds, started = [], time.perf_counter()
    for text in texts:
        before = time.perf_counter()
        answer(pipeline, text)
        seconds.append(time.perf_counter() - before)
    passes.append((time.perf_counter() - started, seconds))
wall, _ = min(passes, key=lambda one: one[0])
fastest = np.min([seconds for _, seconds in passes], axis=0)
print(
    f"Pipeline alone, one row per call: pass {wall:.2f} s, p50 {1000 * np.percentile(fastest, 50):.3f} ms, "
    f"p99 {1000 * np.percentile(fastest, 99):.3f} ms, max {1000 * fastest.max():.3f} ms"
)
print(f"stem cache after the Replay Set: {_stem.cache_info()}")
print(f"max RSS of this process: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB")
