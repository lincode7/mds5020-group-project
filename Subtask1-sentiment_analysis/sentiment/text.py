"""Text-to-text preprocessing of the Pipeline. Every step maps one string to another, and
`STEPS` names them in the order they run: clean, drop numbers, Porter-stem, jieba-segment.

This is the subset of experiments/bakeoff/text.py that the locked configuration uses, with
the same regular expressions, so a text comes out of both unchanged.
"""
import logging
import re
import unicodedata
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

STEPS = ("clean", "drop", "porter", "jieba")
# Distinct Latin words are kept, already stemmed, up to this many. Stemming is a pure
# function, so the bound only decides how often a word is stemmed again.
STEM_CACHE_SIZE = 32768
# jieba builds its dictionary into a cache file, the first time it runs, under the system's
# temporary directory, which has to be writable for it to even look there. The image builds
# that file into this folder instead, so a container with a read-only root starts as well.
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"

XLSX_JUNK = "_x000D_"  # what Excel leaves behind for an escaped carriage return
_FULLWIDTH = {chr(0xFF01 + i): chr(0x21 + i) for i in range(0x5E)}
_FULLWIDTH["\u3000"] = " "  # ideographic space
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
WHITESPACE = re.compile(r"\s+")
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN = re.compile(r"[A-Za-z]+")

_porter = None
_jieba = None


def clean(text):
    """Undo Excel's escaping, drop invisible characters, fold fullwidth forms into ASCII,
    squeeze whitespace."""
    text = text.replace(XLSX_JUNK, " ")
    text = "".join(" " if unicodedata.category(char)[0] == "C" else char for char in text)
    text = text.translate(_FULLWIDTH)
    return WHITESPACE.sub(" ", text).strip()


def drop_numbers(text):
    return _NUMBER.sub(" ", text)


def stem(text):
    """Porter-stem the Latin-alphabet runs; Chinese characters and digits are left alone."""
    return _LATIN.sub(lambda match: _stem(match.group()), text)


def segment(text):
    """Space-separate the jieba tokens of any row that contains Chinese; other rows pass
    through untouched, so English keeps scikit-learn's default tokenization."""
    if not CJK.search(text):
        return text
    return " ".join(_jieba_cut(text))


def warm():
    """Load now what the first request would otherwise load: NLTK for the stemmer, jieba's
    dictionary for the segmenter, and the path jieba takes through characters its
    dictionary does not know."""
    stem("warm up")
    segment("哈空调(600202.SH)2021年度净利润6614.70万元 同比增长31.21%")


@lru_cache(maxsize=STEM_CACHE_SIZE)
def _stem(word):
    global _porter
    if _porter is None:
        from nltk.stem import PorterStemmer

        _porter = PorterStemmer()
    return _porter.stem(word)


def _jieba_cut(text):
    global _jieba
    if _jieba is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)  # jieba 0.42.1 on Python 3.13
            import jieba

        # A tokenizer of this module's own: whatever else in the process does to jieba's
        # default one, this Pipeline segments the same way.
        _jieba = jieba.Tokenizer()
        if (CACHE_DIR / "jieba.cache").is_file():
            _jieba.tmp_dir = str(CACHE_DIR)
        jieba.setLogLevel(logging.WARNING)  # its dictionary loading is logged at DEBUG, every start
    return _jieba.lcut(text)


STEP_FUNCS = {"clean": clean, "drop": drop_numbers, "porter": stem, "jieba": segment}


def apply_steps(text, steps):
    for step in STEPS:
        if step in steps:
            text = STEP_FUNCS[step](text)
    return text


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Applies the named steps to every document; `transform` returns an array of strings."""

    def __init__(self, steps=STEPS):
        self.steps = tuple(steps)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([apply_steps(text, self.steps) for text in X], dtype=object)
