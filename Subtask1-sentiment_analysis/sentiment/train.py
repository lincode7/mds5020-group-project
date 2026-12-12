"""Train the Pipeline and record its CV Score.

    python -I -X utf8 sentiment/train.py --data training_news-sentiment.xlsx --out artifacts

Writes two files into --out. The Artifact, `sentiment_pipeline.pkl`, is what the service
loads. `cv_results.json` holds the number the course asks for, the CV Score: the mean of the
fold-level weighted F1-score from a stratified 5-fold cross-validation on the training data,
where every fold trains the calibrated Pipeline as deployed, and answers with the class that
has the larger probability. It also records the configuration, the versions and a digest of
the training data, so a rerun can be checked against it.

Run it in the image, where the versions are the locked ones:

    docker run --rm -v "$PWD/training_news-sentiment.xlsx:/data/input.xlsx:ro" \\
        -v "$PWD/artifacts:/out" sentiment-image \\
        python -I -X utf8 sentiment/train.py --data /data/input.xlsx --out /out
"""

import argparse
import importlib.metadata as metadata
import json
import os
import pickle
import platform
import sys
import time
from datetime import datetime, timezone

# One BLAS thread, as in the service, so that fits running side by side do not fight over the
# cores. It is not what makes the Artifact reproducible: with twelve threads the file comes
# out the same.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # -I leaves it off sys.path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from sentiment import pipeline
from sentiment.text import CJK, warm

CV_SCORE_DEFINITION = (
    "the mean of the fold-level weighted F1-score from stratified 5-fold cross-validation "
    "on the training data"
)
PACKAGES = ("scikit-learn", "numpy", "scipy", "pandas", "jieba", "nltk", "openpyxl")


def load_data(path):
    """The News Texts and their sentiments, in file order."""
    frame = pd.read_excel(path, usecols=["news_title", "sentiment"])
    texts = np.array([str(text) for text in frame["news_title"]], dtype=object)
    return texts, frame["sentiment"].to_numpy()


def score_fold(truth, predicted, has_chinese):
    """One fold's scores; the weighted F1 over all its rows is what the CV Score averages."""
    per_class = f1_score(truth, predicted, average=None, labels=[-1, 1])

    def weighted_f1(mask):
        return float(f1_score(truth[mask], predicted[mask], average="weighted"))

    return {
        "rows": int(len(truth)),
        "f1_weighted": float(f1_score(truth, predicted, average="weighted")),
        "accuracy": float(accuracy_score(truth, predicted)),
        "f1_weighted_rows_with_chinese": weighted_f1(has_chinese),
        "f1_weighted_rows_without_chinese": weighted_f1(~has_chinese),
        "f1_negative": float(per_class[0]),
        "f1_positive": float(per_class[1]),
    }


def cross_validate(texts, labels):
    """The CV Score, fold by fold. Every fold trains the calibrated Pipeline as deployed and
    scores the rows it held out, the way the service will answer them."""
    has_chinese = np.array([bool(CJK.search(text)) for text in texts])
    splitter = StratifiedKFold(n_splits=pipeline.FOLDS, shuffle=True, random_state=pipeline.SEED)
    folds = []
    for fold, (train, test) in enumerate(splitter.split(texts, labels)):
        started = time.perf_counter()
        model = pipeline.build_pipeline()
        model.fit(texts[train], labels[train])
        predicted, _ = pipeline.answer_many(model, texts[test])
        folds.append({"fold": fold, "seconds": time.perf_counter() - started, **score_fold(labels[test], predicted, has_chinese[test])})
    return folds


def for_saving(model):
    """The fitted Pipeline as it goes into the Artifact, without the one attribute that makes
    training runs differ in bytes while being the same model: a vectorizer caches the id() of
    its stop-word list to skip validating it again, and with no stop words that is the address
    of None, different in every process on Linux. Cleared, and retraining gives a file with the
    SHA-256 of the one shipped. The fitted pipelines are the ones to clear: `model.estimator`
    is still the unfitted specification."""
    for calibrated in model.calibrated_classifiers_:
        for _, vectorizer in calibrated.estimator.named_steps["tfidf"].transformer_list:
            if hasattr(vectorizer, "_stop_words_id"):
                vectorizer._stop_words_id = None
    return model


def train(data, out):
    """Cross-validate, fit on all rows, write the Artifact and cv_results.json."""
    os.makedirs(out, exist_ok=True)
    warm()  # jieba's dictionary is read, not built, by every fit after this
    started = time.perf_counter()
    texts, labels = load_data(data)
    seconds_loading = time.perf_counter() - started

    with threadpool_limits(1):
        started = time.perf_counter()
        folds = cross_validate(texts, labels)
        seconds_cv = time.perf_counter() - started
        model = pipeline.build_pipeline()
        started = time.perf_counter()
        model.fit(texts, labels)
        seconds_fit = time.perf_counter() - started

    artifact = os.path.join(out, pipeline.ARTIFACT_NAME)
    with open(artifact, "wb") as handle:
        pickle.dump(for_saving(model), handle)

    scores = [fold["f1_weighted"] for fold in folds]
    results = {
        "cv_score": float(np.mean(scores)),
        "cv_score_definition": CV_SCORE_DEFINITION,
        "cv_score_std": float(np.std(scores)),
        "folds": folds,
        "configuration": pipeline.CONFIGURATION,
        "training_data": {
            "file": os.path.basename(data),
            "sha256": pipeline.file_digest(data),
            "rows": int(len(texts)),
            "positive_rows": int((labels == 1).sum()),
            "rows_with_chinese": int(sum(bool(CJK.search(text)) for text in texts)),
        },
        "artifact": {
            "file": pipeline.ARTIFACT_NAME,
            "bytes": os.path.getsize(artifact),
            "sha256": pipeline.file_digest(artifact),
        },
        "seconds": {"load_data": seconds_loading, "cross_validation": seconds_cv, "fit": seconds_fit},
        "versions": {"python": platform.python_version(), **{name: metadata.version(name) for name in PACKAGES}},
        "platform": platform.platform(),
        "machine": platform.machine(),
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(os.path.join(out, "cv_results.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="training_news-sentiment.xlsx")
    parser.add_argument("--out", default=os.path.join("artifacts"), help="where the Artifact and cv_results.json go")
    args = parser.parse_args()

    results = train(args.data, args.out)
    folds = ", ".join(f"{100 * fold['f1_weighted']:.2f}" for fold in results["folds"])
    print(
        f"{results['training_data']['rows']} rows. CV Score {100 * results['cv_score']:.2f} "
        f"(folds {folds}); CV took {results['seconds']['cross_validation']:.0f} s, "
        f"fit {results['seconds']['fit']:.1f} s.",
        flush=True,
    )
    print(
        f"Artifact {results['artifact']['bytes']:,} bytes, sha256 {results['artifact']['sha256']}. "
        f"Wrote it and cv_results.json to {args.out}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
