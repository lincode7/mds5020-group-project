"""Throwaway: seconds to load the Artifact, with the baked jieba cache and without it."""
import os
import pathlib
import sys
import time

sys.path.insert(0, "/app")

from sentiment import pipeline, text

if os.environ.get("NO_BAKED_CACHE"):
    text.CACHE_DIR = pathlib.Path("/nonexistent")  # not there, so jieba builds the dictionary itself
started = time.perf_counter()
pipeline.load_pipeline()
print(f"load_pipeline {time.perf_counter() - started:.3f} s, cache dir in use: {text._jieba.tmp_dir}")
