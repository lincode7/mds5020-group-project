"""Diagnostics behind the bakeoff's observations. Writes results/diagnostics.json.

What the tokens look like, how much of a held-out fold was never seen in training, how
CV Score moves with training-set size, and where the finalists' errors fall.

    python -I -X utf8 experiments/diagnostics.py --data training_news-sentiment.xlsx --out experiments/results
"""

import argparse
import json
import os
import sys
from collections import defaultdict

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves it off sys.path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from bakeoff import text
from bakeoff.evaluate import as_config, cross_validate, load_data, score_kind
from bakeoff.space import FEATURES, PREP_STEPS, build_pipeline, describe
from bakeoff.text import CJK, TextPreprocessor, stem

FOLDS = 5
SEED = 42
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
BUCKETS = ("shortest quartile", "second quartile", "third quartile", "longest quartile")


def word_vectorizer(config):
    return FEATURES[config["features"]]["vectorizers"][0]


def cleaned_texts(config, data):
    steps = tuple(PREP_STEPS[config["prep"]]) + (("jieba",) if FEATURES[config["features"]]["jieba"] else ())
    return TextPreprocessor(steps).transform(data.texts)


def top_tokens(config, data, count=25):
    """The tokens that reach the most documents, and what kind they are."""
    cleaned = cleaned_texts(config, data)
    vectorizer = TfidfVectorizer(**word_vectorizer(config)).fit(cleaned)
    analyzer, index = vectorizer.build_analyzer(), vectorizer.vocabulary_
    documents = np.zeros(len(index), dtype=int)
    for text in cleaned:
        documents[np.unique([index[token] for token in analyzer(text)])] += 1
    names = vectorizer.get_feature_names_out()
    longest = max((len(name) for name in names), default=0)
    return {
        "configuration": describe(config),
        "tokens": len(names),
        "most_frequent": [
            {"token": names[i], "documents": int(documents[i])} for i in np.argsort(-documents)[:count]
        ],
        "pure_digit_tokens": sum(name.isdigit() for name in names),
        "tokens_with_chinese": sum(bool(CJK.search(name)) for name in names),
        "longest_tokens": sorted(names, key=len, reverse=True)[:5],
        "tokens_of_10_or_more_characters": sum(len(name) >= 10 for name in names) if longest >= 10 else 0,
    }


def unseen_tokens(config, data):
    """Share of a held-out fold's token occurrences that the training fold never saw."""
    totals = {False: [0, 0], True: [0, 0]}  # has Chinese -> [unseen, all]
    texts, labels = data.texts, data.labels
    for train, test in StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(texts, labels):
        pipeline = build_pipeline(config)
        pipeline.fit(texts[train], labels[train])
        analyzer = pipeline.named_steps["tfidf"].build_analyzer()
        vocabulary = pipeline.named_steps["tfidf"].vocabulary_
        held_out = pipeline.named_steps["prep"].transform(texts[test])
        for text, chinese in zip(held_out, data.has_chinese[test]):
            tokens = analyzer(text)
            totals[bool(chinese)][0] += sum(token not in vocabulary for token in tokens)
            totals[bool(chinese)][1] += len(tokens)
    return {
        "configuration": describe(config),
        "unseen_share_chinese": totals[True][0] / totals[True][1],
        "unseen_share_no_chinese": totals[False][0] / totals[False][1],
        "tokens_per_row_chinese": totals[True][1] / int(data.has_chinese.sum()),
        "tokens_per_row_no_chinese": totals[False][1] / int((~data.has_chinese).sum()),
    }


def learning_curve(config, data):
    """CV Score when each training fold is cut down to a fraction of its rows."""
    texts, labels = data.texts, data.labels
    points = {fraction: [] for fraction in FRACTIONS}
    training = {fraction: [] for fraction in FRACTIONS}
    for train, test in StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(texts, labels):
        for fraction in FRACTIONS:
            kept = train
            if fraction < 1.0:
                kept, _ = train_test_split(
                    train, train_size=fraction, stratify=labels[train], random_state=0
                )
            pipeline = build_pipeline(config)
            pipeline.fit(texts[kept], labels[kept])
            points[fraction].append(
                f1_score(labels[test], pipeline.predict(texts[test]), average="weighted")
            )
            training[fraction].append(
                f1_score(labels[kept], pipeline.predict(texts[kept]), average="weighted")
            )
    return {
        "configuration": describe(config),
        "rows": [int(round(fraction * 0.8 * len(labels))) for fraction in FRACTIONS],
        "cv_score": [float(np.mean(points[fraction])) for fraction in FRACTIONS],
        "training_f1": [float(np.mean(training[fraction])) for fraction in FRACTIONS],
    }


def stemming_coverage(data):
    """Does Porter stemming generalize to words a training fold never saw, and would a
    dictionary frozen on the training fold keep that gain? If it does, the Artifact can
    carry the dictionary and the image needs no NLTK."""
    plain = cleaned_texts(dict(prep="drop", features="w1"), data)
    stemmed = cleaned_texts(dict(prep="drop_porter", features="w1"), data)
    unseen = {False: defaultdict(lambda: [0, 0]), True: defaultdict(lambda: [0, 0])}
    for train, test in StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(plain, data.labels):
        vectorizer = TfidfVectorizer().fit(plain[train])
        analyzer = vectorizer.build_analyzer()
        plain_vocabulary = set(vectorizer.vocabulary_)
        stemmed_vocabulary = set(TfidfVectorizer().fit(stemmed[train]).vocabulary_)
        dictionary = {word: stem(word) for word in plain_vocabulary}
        for row in test:
            tokens = analyzer(plain[row])
            full = analyzer(stemmed[row])
            frozen = [dictionary.get(token, token) for token in tokens]
            chinese = bool(data.has_chinese[row])
            for name, words, vocabulary in (
                ("no stemming", tokens, plain_vocabulary),
                ("Porter stemming", full, stemmed_vocabulary),
                ("dictionary frozen on the training fold", frozen, stemmed_vocabulary),
            ):
                unseen[chinese][name][0] += sum(word not in vocabulary for word in words)
                unseen[chinese][name][1] += len(words)
    out = {}
    for name in ("no stemming", "Porter stemming", "dictionary frozen on the training fold"):
        out[name] = {
            "unseen_share_chinese": unseen[True][name][0] / unseen[True][name][1],
            "unseen_share_no_chinese": unseen[False][name][0] / unseen[False][name][1],
        }
    return out


def threshold_by_language(scores, labels, chinese, fold_of, kind):
    """Would a threshold chosen per language group beat one threshold for everything?

    Both thresholds are chosen on four folds and scored on the fifth.
    """
    candidates = np.unique(np.quantile(scores, np.linspace(0, 1, 201)))

    def f1_at(threshold, mask):
        return f1_score(
            labels[mask], np.where(scores[mask] > threshold, 1, -1), average="weighted"
        )

    def best_on(mask):
        return max(candidates, key=lambda threshold: f1_at(threshold, mask))

    default = 0.5 if kind == "probability" else 0.0
    one_threshold, per_language, at_default = [], [], []
    for fold in range(FOLDS):
        test, rest = fold_of == fold, fold_of != fold
        at_default.append(f1_at(default, test))
        one_threshold.append(f1_at(best_on(rest), test))
        predicted = np.where(scores[test] > best_on(rest), 1, -1)
        for group in (chinese, ~chinese):
            chosen = scores[test][group[test]] > best_on(rest & group)
            predicted[group[test]] = np.where(chosen, 1, -1)
        per_language.append(f1_score(labels[test], predicted, average="weighted"))
    return {
        "default_threshold": float(np.mean(at_default)),
        "one_threshold": float(np.mean(one_threshold)),
        "one_threshold_per_language": float(np.mean(per_language)),
    }


def error_profile(config, data):
    """Out-of-fold errors of one configuration, split by class, language and length."""
    cv = cross_validate(lambda: build_pipeline(config), data, seed=SEED, keep_scores=True)
    threshold = 0.5 if score_kind(config) == "probability" else 0.0
    predicted = np.where(cv["scores"] > threshold, 1, -1)
    labels = data.labels
    correct = predicted == labels
    by_class = f1_score(labels, predicted, average=None, labels=[-1, 1])
    length = np.array([len(text) for text in cleaned_texts(config, data)])
    edges = np.quantile(length, [0.25, 0.5, 0.75])
    bucket = np.digitize(length, edges)
    profile = {
        "configuration": describe(config),
        "cv_score": float(np.mean(cv["f1"])),
        "f1_negative": float(by_class[0]),
        "f1_positive": float(by_class[1]),
        "negative_predicted_positive": int(((predicted == 1) & (labels == -1)).sum()),
        "positive_predicted_negative": int(((predicted == -1) & (labels == 1)).sum()),
        "accuracy_by_length": {
            name: {"rows": int((bucket == i).sum()), "accuracy": float(correct[bucket == i].mean())}
            for i, name in enumerate(BUCKETS)
        },
        "length_edges": [float(edge) for edge in edges],
        "accuracy_chinese": float(correct[data.has_chinese].mean()),
        "accuracy_no_chinese": float(correct[~data.has_chinese].mean()),
        "accuracy_on_conflicting_texts": float(correct[data.is_conflict].mean()),
        "accuracy_on_same_label_repeats": float(correct[data.is_repeat].mean()),
        "accuracy_on_the_rest": float(correct[~(data.is_conflict | data.is_repeat)].mean()),
    }
    for name, mask in (
        ("chinese", data.has_chinese),
        ("no_chinese", ~data.has_chinese),
    ):
        per_class = f1_score(labels[mask], predicted[mask], average=None, labels=[-1, 1])
        profile[f"f1_negative_{name}"] = float(per_class[0])
        profile[f"f1_positive_{name}"] = float(per_class[1])
    profile.update(
        threshold_by_language(
            cv["scores"], labels, data.has_chinese, cv["fold_of"], score_kind(config)
        )
    )
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    args = parser.parse_args()
    data = load_data(args.data)
    anchor = dict(prep="raw", features="w1", classifier="svc", param=1, class_weight="none", tf="default")
    jieba_words = dict(prep="clean", features="w2jr", classifier="svc", param=1, class_weight="none", tf="default")
    report = {
        "rows": len(data),
        "conflicting_rows": int(data.is_conflict.sum()),
        "same_label_repeat_rows": int(data.is_repeat.sum()),
        "top_tokens": [
            top_tokens(config, data)
            for config in (
                anchor,
                {**anchor, "prep": "clean"},
                {**anchor, "prep": "mask", "features": "w12"},
                jieba_words,
            )
        ],
        "unseen_tokens": [unseen_tokens(config, data) for config in (anchor, jieba_words)],
        "stemming_coverage": stemming_coverage(data),
        "learning_curve": [learning_curve(anchor, data)],
        "error_profiles": [],
    }
    finalists_path = os.path.join(args.out, "finalists.csv")
    if os.path.exists(finalists_path):
        finalists = pd.read_csv(finalists_path)
        lanes = finalists[
            ~finalists["lane"].str.startswith(("best of arm", "seed-42 number"))
        ]
        with threadpool_limits(1):
            for _, row in lanes.iterrows():
                config = as_config(row)
                report["error_profiles"].append(error_profile(config, data))
            best = lanes.sort_values("f1_seeds_mean", ascending=False).iloc[0]
            report["learning_curve"].append(learning_curve(as_config(best), data))
    with open(os.path.join(args.out, "diagnostics.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print(f"wrote {os.path.join(args.out, 'diagnostics.json')}")


if __name__ == "__main__":
    main()
