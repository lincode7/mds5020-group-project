"""Loading the training set and taking the measurements every configuration goes through."""

import pickle
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from threadpoolctl import threadpool_limits

from bakeoff.space import NO_WEIGHT, build_pipeline, count_features
from bakeoff.text import CJK, WHITESPACE

FOLDS = 5
REPLAY_SIZE = 2000
REPLAY_SEED = 2026
LATENCY_WARMUP = 50
DEDUP_RULES = ("none", "dedup_same", "dedup_conflict")


@dataclass(frozen=True)
class Dataset:
    texts: np.ndarray  # object array of str
    labels: np.ndarray  # 1 or -1
    has_chinese: np.ndarray
    text_id: np.ndarray  # rows sharing a normalized text share an id
    is_repeat: np.ndarray  # an earlier row has the same text and the same label
    is_conflict: np.ndarray  # the text also appears with the other label

    def __len__(self):
        return len(self.labels)

    def keep_for_training(self, train_index, rule):
        """Apply a de-duplication rule to a training fold. Test folds are never filtered, so
        the rules are compared on identical test rows."""
        if rule == "dedup_same":
            return train_index[~self.is_repeat[train_index]]
        if rule == "dedup_conflict":
            return train_index[~(self.is_repeat[train_index] | self.is_conflict[train_index])]
        if rule != "none":
            raise ValueError(rule)
        return train_index


def load_data(path):
    frame = pd.read_excel(path)
    texts = np.array([str(text) for text in frame["news_title"]], dtype=object)
    labels = frame["sentiment"].to_numpy()
    normalized = [WHITESPACE.sub(" ", text).strip() for text in texts]
    labels_by_text = defaultdict(set)
    for text, label in zip(normalized, labels):
        labels_by_text[text].add(label)
    ids, seen = {}, {}
    text_id = np.empty(len(texts), dtype=int)
    is_repeat = np.zeros(len(texts), dtype=bool)
    for row, (text, label) in enumerate(zip(normalized, labels)):
        text_id[row] = ids.setdefault(text, row)
        is_repeat[row] = label in seen.setdefault(text, set())
        seen[text].add(label)
    is_conflict = np.array([len(labels_by_text[text]) > 1 for text in normalized])
    return Dataset(
        texts=texts,
        labels=labels,
        has_chinese=np.array([bool(CJK.search(text)) for text in texts]),
        text_id=text_id,
        is_repeat=is_repeat,
        is_conflict=is_conflict,
    )


def replay_indices(size, count=REPLAY_SIZE, seed=REPLAY_SEED):
    """A fixed, uniformly sampled subset of row numbers, replayed in row order."""
    chosen = np.random.default_rng(seed).choice(size, size=count, replace=False)
    return np.sort(chosen)


def decision_scores(pipeline, texts):
    """A monotone score per row; probability where the classifier has one, otherwise the
    signed distance. Thresholds are swept on it later."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(texts)[:, list(pipeline.classes_).index(1)]
    return pipeline.decision_function(texts)


def score_kind(config):
    return "decision" if config["classifier"] == "svc" else "probability"


def cross_validate(make_pipeline, data, seed=42, rows=None, by_text=False, train_rule="none", keep_scores=False):
    """Stratified 5-fold CV; the whole pipeline is refitted in every fold.

    rows restricts the CV to a subset, by_text switches to StratifiedGroupKFold so that
    identical texts never straddle folds, and train_rule filters training folds only.
    """
    index = np.arange(len(data)) if rows is None else np.asarray(rows)
    texts, labels, chinese = data.texts[index], data.labels[index], data.has_chinese[index]
    splitter_class = StratifiedGroupKFold if by_text else StratifiedKFold
    splitter = splitter_class(n_splits=FOLDS, shuffle=True, random_state=seed)
    split_args = (texts, labels, data.text_id[index]) if by_text else (texts, labels)
    out = {"f1": [], "accuracy": [], "f1_chinese": [], "f1_english": [], "train_f1": []}
    scores = np.full(len(index), np.nan)
    fold_of = np.empty(len(index), dtype=int)
    started = time.perf_counter()
    for fold, (train, test) in enumerate(splitter.split(*split_args)):
        train = data.keep_for_training(train, train_rule)
        pipeline = make_pipeline()
        pipeline.fit(texts[train], labels[train])
        predicted = pipeline.predict(texts[test])
        out["f1"].append(f1_score(labels[test], predicted, average="weighted"))
        out["accuracy"].append(float((predicted == labels[test]).mean()))
        out["train_f1"].append(
            f1_score(labels[train], pipeline.predict(texts[train]), average="weighted")
        )
        for name, mask in (("f1_chinese", chinese[test]), ("f1_english", ~chinese[test])):
            if len(np.unique(labels[test][mask])) == 2:
                out[name].append(f1_score(labels[test][mask], predicted[mask], average="weighted"))
        if keep_scores:
            scores[test] = decision_scores(pipeline, texts[test])
            fold_of[test] = fold
    out["seconds"] = time.perf_counter() - started
    out["scores"] = scores
    out["fold_of"] = fold_of
    return out


def summarize_cv(cv):
    """Fold-level weighted F1 as CV Score, as CONTEXT.md defines it."""
    row = {"f1_mean": float(np.mean(cv["f1"])), "f1_std": float(np.std(cv["f1"]))}
    for fold, value in enumerate(cv["f1"]):
        row[f"f1_fold_{fold}"] = float(value)
    row["accuracy"] = float(np.mean(cv["accuracy"]))
    row["train_f1"] = float(np.mean(cv["train_f1"]))
    for name in ("f1_chinese", "f1_english"):
        row[name] = float(np.mean(cv[name])) if cv[name] else float("nan")
    row["cv_seconds"] = cv["seconds"]
    return row


def time_predictions(predict, texts, passes=1, warmup=LATENCY_WARMUP):
    """Time one-row calls made in sequence.

    Returns per-row wall seconds for each pass, each pass's wall total, and each pass's
    CPU seconds; the last is what other work on the machine cannot inflate.
    """
    for text in texts[:warmup]:
        predict([text])
    per_row, totals, cpu_totals = [], [], []
    for _ in range(passes):
        rows, started, cpu_started = [], time.perf_counter(), time.process_time()
        for text in texts:
            before = time.perf_counter()
            predict([text])
            rows.append(time.perf_counter() - before)
        totals.append(time.perf_counter() - started)
        cpu_totals.append(time.process_time() - cpu_started)
        per_row.append(rows)
    return np.array(per_row), totals, cpu_totals


def latency_summary(per_row, totals, cpu_totals):
    """p50 and p99 over each row's fastest pass, which is the part of its time the machine's
    other work cannot inflate; pass totals and CPU time per row in ms."""
    fastest_row = np.min(per_row, axis=0)
    return {
        "p50_ms": 1000 * float(np.percentile(fastest_row, 50)),
        "p99_ms": 1000 * float(np.percentile(fastest_row, 99)),
        "pass_ms_best": 1000 * float(min(totals)),
        "pass_ms_median": 1000 * float(np.median(totals)),
        "cpu_ms_per_row": 1000 * float(min(cpu_totals)) / len(fastest_row),
    }


def evaluate_config(config, data, replay):
    """CV, then a full-data fit timed, replayed once and pickled. Runs inside a worker."""
    with threadpool_limits(1):
        cv = cross_validate(lambda: build_pipeline(config), data)
        pipeline = build_pipeline(config)
        started = time.perf_counter()
        pipeline.fit(data.texts, data.labels)
        fit_seconds = time.perf_counter() - started
        per_row, totals, cpu_totals = time_predictions(pipeline.predict, replay)
        return {
            **config,
            "n_features": count_features(pipeline),
            "n_rows": len(data),
            **summarize_cv(cv),
            "fit_seconds": fit_seconds,
            **latency_summary(per_row, totals, cpu_totals),
            "artifact_bytes": len(pickle.dumps(pipeline)),
        }


def threshold_analysis(scores, labels, fold_of, kind):
    """How much a decision threshold other than the default would be worth.

    f1_at_best picks the threshold on the same out-of-fold scores it is scored on and is
    therefore optimistic; f1_nested picks it on four folds and scores the fifth.
    """
    everything = np.ones(len(scores), dtype=bool)
    candidates = np.unique(np.quantile(scores, np.linspace(0, 1, 201)))

    def f1_at(threshold, mask):
        predicted = np.where(scores[mask] > threshold, 1, -1)
        return f1_score(labels[mask], predicted, average="weighted")

    default = 0.5 if kind == "probability" else 0.0
    best = max(candidates, key=lambda threshold: f1_at(threshold, everything))
    nested = [
        f1_at(max(candidates, key=lambda t: f1_at(t, fold_of != fold)), fold_of == fold)
        for fold in range(FOLDS)
    ]
    return {
        "f1_at_default_threshold": f1_at(default, everything),
        "f1_at_best_threshold": f1_at(best, everything),
        "best_threshold": float(best),
        "f1_threshold_nested": float(np.mean(nested)),
    }


def as_config(row):
    """Rebuild a config dict from a grid row."""
    return {
        "prep": row["prep"],
        "features": row["features"],
        "classifier": row["classifier"],
        "param": float(row["param"]) if isinstance(row["param"], str) else row["param"],
        "class_weight": NO_WEIGHT if row.get("class_weight") in (None, NO_WEIGHT) else "balanced",
        "tf": row.get("tf", "default"),
    }
