"""Throwaway: how large the stemmer's cache can get, and what a 4,000-character request costs."""
import re
import sys
import time

sys.path.insert(0, "/app")

import pandas as pd

from sentiment import text
from sentiment.pipeline import answer, load_pipeline

frame = pd.read_excel("/data/input.xlsx", usecols=["news_title"])
words = set()
for value in frame["news_title"]:
    words.update(text._LATIN.findall(text.drop_numbers(text.clean(str(value)))))
print("distinct Latin words in the training data:", len(words))

text.warm()
def rss_mib():
    return int(open("/proc/self/statm").read().split()[1]) * 4096 // 1048576

before = rss_mib()
for i in range(text.STEM_CACHE_SIZE):
    text._stem(f"winning{i}ing")
print(f"RSS {before} -> {rss_mib()} MiB with the cache full at {text._stem.cache_info().currsize} entries")

pipeline = load_pipeline()
positive = "Profit rose 12% to EUR 5 mn from EUR 3.1 a year earlier, and the company raised its outlook. "
chinese = "哈空调(600202.SH)2021年度净利润6614.70万元 同比增长31.21%"
samples = {
    "one short English row": positive * 1,
    "4,000 chars, English": positive[:4000],
    "4,000 chars, no spaces": "a" * 4000,
    "4,000 chars, Chinese": chinese[:4000],
    "4,000 chars, digits dropped": ("profit 1234567890 rose " * 400)[:4000],
}
for label, sample in samples.items():
    seconds = []
    for _ in range(100):
        started = time.perf_counter()
        answer(pipeline, sample)
        seconds.append(time.perf_counter() - started)
    seconds.sort()
    print(f"{label:28} p50 {1000 * seconds[50]:6.2f} ms   max {1000 * seconds[-1]:6.2f} ms")
