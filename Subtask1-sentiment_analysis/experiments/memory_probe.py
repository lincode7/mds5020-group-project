"""Print what a loaded Artifact costs a fresh interpreter: resident memory and first-request
latency. Always run in a fresh process:

    python -I -X utf8 experiments/memory_probe.py experiments/results/artifacts/0.pkl

RSS is read four times: after the imports the service needs, with the Artifact loaded,
after one English request, and after one Chinese request. The last two trigger whatever the
pipeline imports lazily, NLTK for a stemmer and jieba for segmentation.
"""

import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves it off sys.path

import numpy as np  # noqa: E402  (imported before the Artifact, as the service does)
import sklearn.pipeline  # noqa: E402, F401

from bakeoff.rss import rss_bytes  # noqa: E402

ENGLISH_SAMPLE = "Operating profit rose to EUR 103.4 mn from EUR 23.2 in the corresponding period in 2006 ."
CHINESE_SAMPLE = "哈空调(600202.SH)2021年度净利润6614.70万元 同比增长31.21%"


def main():
    artifact = sys.argv[1]
    after_imports = rss_bytes()
    with open(artifact, "rb") as handle:
        pipeline = pickle.load(handle)
    after_load = rss_bytes()
    started = time.perf_counter()
    pipeline.predict(np.array([ENGLISH_SAMPLE], dtype=object))
    first_request_ms = 1000 * (time.perf_counter() - started)
    started = time.perf_counter()
    pipeline.predict(np.array([CHINESE_SAMPLE], dtype=object))
    chinese_request_ms = 1000 * (time.perf_counter() - started)
    print(
        json.dumps(
            {
                "rss_imports_bytes": after_imports,
                "rss_loaded_bytes": after_load,
                "rss_warm_bytes": rss_bytes(),
                "first_request_ms": first_request_ms,
                "chinese_request_ms": chinese_request_ms,
            }
        )
    )


if __name__ == "__main__":
    main()
