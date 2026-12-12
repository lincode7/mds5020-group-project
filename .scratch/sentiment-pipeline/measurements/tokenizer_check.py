"""Throwaway: does the module's tokenizer, on the baked cache, cut as jieba's default one?"""
import json
import os
import sys

sys.path.insert(0, "/app")

import jieba

from sentiment import text

text.warm()
with open("/app/tests/replay_set.json", encoding="utf-8") as handle:
    chinese = [t for t in json.load(handle) if text.CJK.search(t)]
differ = [t for t in chinese if " ".join(text._jieba.lcut(t)) != " ".join(jieba.dt.lcut(t))]
print(len(chinese), "Chinese rows;", len(differ), "cut differently by the module's tokenizer and jieba's default")
print("module tokenizer tmp_dir:", text._jieba.tmp_dir, "| default tokenizer tmp_dir:", jieba.dt.tmp_dir)
print("default tokenizer wrote its cache:", os.path.exists("/tmp/jieba.cache"))
