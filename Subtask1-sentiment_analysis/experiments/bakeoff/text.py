"""Text-to-text preprocessing. Every step maps one string to another."""
import os
import re
import unicodedata
import warnings
from functools import lru_cache

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

XLSX_JUNK = "_x000D_"  # what Excel leaves behind for an escaped carriage return
_FULLWIDTH = {chr(0xFF01 + i): chr(0x21 + i) for i in range(0x5E)}
_FULLWIDTH["\u3000"] = " "  # ideographic space
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
WHITESPACE = re.compile(r"\s+")
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN = re.compile(r"[A-Za-z]+")
_DIGITS_TO_ZERO = str.maketrans("123456789", "000000000")

# Loughran-McDonald (p. 12) count a negation within three words of a positive word as a
# signal in its own right, so these stay in the text when stop words are dropped.
NEGATIONS = frozenset(
    "no not nor neither never none nobody noone nothing cannot cant couldnt hasnt without".split()
)
_STOP_ALL = re.compile(r"(?iu)\b(?:" + "|".join(sorted(ENGLISH_STOP_WORDS)) + r")\b")
_STOP_KEEP_NEGATION = re.compile(
    r"(?iu)\b(?:" + "|".join(sorted(ENGLISH_STOP_WORDS - NEGATIONS)) + r")\b"
)

_porter = None
_lemmatizer = None
_jieba = None


def clean(text):
    """Undo Excel's escaping, drop invisible characters, fold fullwidth forms into ASCII,
    squeeze whitespace."""
    text = text.replace(XLSX_JUNK, " ")
    text = "".join(" " if unicodedata.category(char)[0] == "C" else char for char in text)
    text = text.translate(_FULLWIDTH)
    return WHITESPACE.sub(" ", text).strip()


def mask_numbers(text):
    """Every number becomes the placeholder num."""
    return _NUMBER.sub(" num ", text)


def drop_numbers(text):
    return _NUMBER.sub(" ", text)


def zero_numbers(text):
    """Digits collapse to 0, so 12.7% and 83.0 keep their shape but not their value."""
    return text.translate(_DIGITS_TO_ZERO)


def stem(text):
    """Porter-stem the Latin-alphabet runs; Chinese characters and digits are left alone."""
    return _LATIN.sub(lambda match: _stem(match.group()), text)


def lemmatize(text):
    """WordNet lemmatization of the Latin-alphabet runs, as a noun and then as a verb."""
    return _LATIN.sub(lambda match: _lemma(match.group()), text)


def drop_stop_words(text):
    return _STOP_ALL.sub(" ", text)


def drop_stop_words_keep_negation(text):
    return _STOP_KEEP_NEGATION.sub(" ", text)


def segment(text):
    """Space-separate the jieba tokens of any row that contains Chinese; other rows pass
    through untouched, so English keeps scikit-learn's default tokenization."""
    if not CJK.search(text):
        return text
    return " ".join(_jieba_cut(text))


def ensure_wordnet(directory):
    """Make the WordNet corpus findable, downloading it into `directory` when missing."""
    import nltk

    os.makedirs(directory, exist_ok=True)
    # Register the directory on both channels NLTK consults: this process's data path, and
    # NLTK_DATA, which is how freshly spawned worker processes find it.
    os.environ["NLTK_DATA"] = os.pathsep.join(
        part for part in (directory, os.environ.get("NLTK_DATA", "")) if part
    )
    # Registering before the first lookup matters: NLTK 3.9.4 warns about any corpus it
    # opens from outside its registered data paths.
    if directory not in nltk.data.path:
        nltk.data.path.insert(0, directory)
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        if not nltk.download("wordnet", download_dir=directory, quiet=True):
            raise RuntimeError(f"could not download wordnet into {directory}")


def warm_jieba():
    """Load jieba's dictionary now. Called in the parent process so that parallel workers
    read a finished cache file instead of racing to write it."""
    _jieba_cut("预热")


@lru_cache(maxsize=None)
def _stem(word):
    global _porter
    if _porter is None:
        from nltk.stem import PorterStemmer

        _porter = PorterStemmer()
    return _porter.stem(word)


@lru_cache(maxsize=None)
def _lemma(word):
    global _lemmatizer
    if _lemmatizer is None:
        from nltk.stem import WordNetLemmatizer

        _lemmatizer = WordNetLemmatizer()
    noun = _lemmatizer.lemmatize(word, "n")
    return noun if noun != word else _lemmatizer.lemmatize(word, "v")


def _jieba_cut(text):
    global _jieba
    if _jieba is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)  # jieba 0.42.1 on Python 3.13
            import jieba

        _jieba = jieba
    return _jieba.lcut(text)


# Steps always run in this order, whichever subset a configuration names.
ORDER = ("clean", "mask", "drop", "zero", "porter", "lemma", "stop_neg", "stop_all", "jieba")
STEP_FUNCS = {
    "clean": clean,
    "mask": mask_numbers,
    "drop": drop_numbers,
    "zero": zero_numbers,
    "porter": stem,
    "lemma": lemmatize,
    "stop_neg": drop_stop_words_keep_negation,
    "stop_all": drop_stop_words,
    "jieba": segment,
}

# A preprocessing name is the set of steps it stands for; every name but raw starts with clean.
# The compound names stack a number treatment and a stemmer; stage C of the bakeoff runs them.
PREP_STEPS = {
    "raw": (),
    "clean": ("clean",),
    "mask": ("clean", "mask"),
    "drop": ("clean", "drop"),
    "zero": ("clean", "zero"),
    "porter": ("clean", "porter"),
    "lemma": ("clean", "lemma"),
    "stop_neg": ("clean", "stop_neg"),
    "stop_all": ("clean", "stop_all"),
    "drop_porter": ("clean", "drop", "porter"),
    "drop_lemma": ("clean", "drop", "lemma"),
    "mask_porter": ("clean", "mask", "porter"),
    "mask_lemma": ("clean", "mask", "lemma"),
}
PREP_LABELS = {
    "raw": "none",
    "clean": "basic cleaning",
    "mask": "+ numbers as placeholder",
    "drop": "+ numbers dropped",
    "zero": "+ digits zeroed",
    "porter": "+ Porter stemming",
    "lemma": "+ WordNet lemmatization",
    "stop_neg": "+ stop words dropped, negations kept",
    "stop_all": "+ all stop words dropped",
    "drop_porter": "+ numbers dropped, Porter stemming",
    "drop_lemma": "+ numbers dropped, WordNet lemmatization",
    "mask_porter": "+ numbers as placeholder, Porter stemming",
    "mask_lemma": "+ numbers as placeholder, WordNet lemmatization",
}


def apply_steps(text, steps):
    for step in ORDER:
        if step in steps:
            text = STEP_FUNCS[step](text)
    return text


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Applies the named steps to every document; `transform` returns an array of strings."""

    def __init__(self, steps=()):
        self.steps = tuple(steps)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([apply_steps(text, self.steps) for text in X], dtype=object)
