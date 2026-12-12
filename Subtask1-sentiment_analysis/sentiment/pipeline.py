"""The Pipeline as deployed: how it is built, fitted, loaded and asked for an answer.

Preprocessing is `sentiment.text`. Its output feeds two TF-IDF vectorizers whose features are
concatenated: word 1-2 grams over jieba's tokens, and character 2-5 grams within words. A
linear SVM with C=1 sits on top. It has no probability, so a sigmoid is fitted on the
scores of a stratified 5-fold cross-validation (`ensemble=False`: one Pipeline, fitted on all
the data, answers; each request transforms its text once). The sentiment is the class with
the larger probability.
"""
import hashlib
import os
import pickle
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from sentiment.text import STEPS, TextPreprocessor, warm

SEED = 42  # the CV split, the sigmoid's inner split, and LinearSVC's shuffling
FOLDS = 5
MAX_INPUT_CHARS = 4000  # the longest News Text in the training data has 298
ARTIFACT_NAME = "sentiment_pipeline.pkl"

CONFIGURATION = {
    "preprocessing": list(STEPS),
    "word_features": {
        "analyzer": "word",
        "ngram_range": (1, 2),
        "token_pattern": r"(?u)\b\w+\b",  # the default drops the single characters jieba cuts
    },
    "char_features": {"analyzer": "char_wb", "ngram_range": (2, 5), "min_df": 2},
    "classifier": {"type": "LinearSVC", "C": 1, "class_weight": None, "random_state": SEED},
    "calibration": {
        "method": "sigmoid",
        "ensemble": False,
        "cv": f"StratifiedKFold(n_splits={FOLDS}, shuffle=True, random_state={SEED})",
    },
    "decision": "the class with the larger probability",
}


def build_pipeline():
    """The Pipeline before fitting."""
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(**CONFIGURATION["word_features"])),
            ("char", TfidfVectorizer(**CONFIGURATION["char_features"])),
        ]
    )
    svm = Pipeline(
        [
            ("prep", TextPreprocessor(STEPS)),
            ("tfidf", features),
            ("clf", LinearSVC(C=1, random_state=SEED)),
        ]
    )
    inner = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    return CalibratedClassifierCV(svm, method="sigmoid", cv=inner, ensemble=False)


def answer_many(pipeline, texts):
    """(sentiments, probabilities) for a sequence of News Texts. Each row is transformed once:
    the sentiment is the class with the larger probability, and the probability is that of
    the predicted sentiment."""
    probability = pipeline.predict_proba(texts)
    best = probability.argmax(axis=1)
    return pipeline.classes_[best], probability[np.arange(len(best)), best]


def answer(pipeline, text):
    """(sentiment, probability) for one News Text."""
    sentiments, probabilities = answer_many(pipeline, [text])
    return int(sentiments[0]), float(probabilities[0])


def artifact_path():
    """Where the service reads the Artifact from; SENTIMENT_ARTIFACT points elsewhere."""
    if os.environ.get("SENTIMENT_ARTIFACT"):
        return Path(os.environ["SENTIMENT_ARTIFACT"])
    return Path(__file__).resolve().parent.parent / "artifacts" / ARTIFACT_NAME


def load_pipeline(path=None):
    """Unpickle the Artifact and get it ready: everything a request would load lazily is
    loaded here instead."""
    with open(path or artifact_path(), "rb") as handle:
        pipeline = pickle.load(handle)
    warm()
    answer_many(pipeline, ("Profit rose 12% to EUR 5 mn.", "哈空调(600202.SH)2021年度净利润6614.70万元"))
    return pipeline


def file_digest(path):
    """SHA-256 of a file, as hex."""
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
