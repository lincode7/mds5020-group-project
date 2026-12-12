"""The Pipeline as deployed, the bakeoff's pipeline inside a fitted sigmoid, and its CV."""

import numpy as np
from scipy.special import expit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from bakeoff.evaluate import FOLDS
from bakeoff.space import build_pipeline

SEED = 42  # the fold split the sigmoid is fitted on, the bakeoff's protocol split


def build_calibrated(config, ensemble=False):
    """The Pipeline as it will be deployed: the bakeoff's pipeline inside a sigmoid fitted
    on cross-validated predictions. ensemble=False answers from the one pipeline fitted on
    all the data; the default keeps one per fold and averages them."""
    inner = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    return CalibratedClassifierCV(
        build_pipeline(config), method="sigmoid", cv=inner, ensemble=ensemble
    )


def answers(estimator, texts):
    """How the service answers: the label is the class with the larger probability."""
    probability = estimator.predict_proba(texts)
    labels = estimator.classes_[probability.argmax(axis=1)]
    positive = probability[:, list(estimator.classes_).index(1)]
    return labels, positive


def calibrated_cv(config, data, seeds):
    """The CV Score of the Pipeline as deployed, fold by fold, next to the bare
    LinearSVC's on the same folds. The out-of-fold answers of the first seed are kept."""
    out = {"seeds": {}}
    n = len(data)
    with threadpool_limits(1):
        for seed in seeds:
            labels, plain_labels, positive, margin = (np.empty(n) for _ in range(4))
            f1, f1_plain, f1_chinese, f1_english = [], [], [], []
            splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
            for train, test in splitter.split(data.texts, data.labels):
                calibrated = build_calibrated(config)
                calibrated.fit(data.texts[train], data.labels[train])
                labels[test], positive[test] = answers(calibrated, data.texts[test])
                plain = build_pipeline(config)
                plain.fit(data.texts[train], data.labels[train])
                plain_labels[test] = plain.predict(data.texts[test])
                margin[test] = plain.decision_function(data.texts[test])
                truth, chinese = data.labels[test], data.has_chinese[test]
                f1.append(f1_score(truth, labels[test], average="weighted"))
                f1_plain.append(f1_score(truth, plain_labels[test], average="weighted"))
                f1_chinese.append(f1_score(truth[chinese], labels[test][chinese], average="weighted"))
                f1_english.append(f1_score(truth[~chinese], labels[test][~chinese], average="weighted"))
            out["seeds"][str(seed)] = {
                "f1_mean": float(np.mean(f1)),
                "f1_plain_mean": float(np.mean(f1_plain)),
                "f1_chinese": float(np.mean(f1_chinese)),
                "f1_english": float(np.mean(f1_english)),
                "rows_where_label_differs_from_linear_svc": int((labels != plain_labels).sum()),
            }
            if seed == seeds[0]:
                # Calibration is not graded; the log loss only shows the probability is informed.
                predicted = np.where(labels == 1, positive, 1 - positive)
                out["out_of_fold"] = {
                    "seed": seed,
                    "log_loss_calibrated": float(log_loss(data.labels, positive, labels=[-1, 1])),
                    "log_loss_sigmoid_of_margin": float(
                        log_loss(data.labels, expit(margin), labels=[-1, 1])
                    ),
                    "probability_of_predicted_class_min": float(predicted.min()),
                    "probability_of_predicted_class_median": float(np.median(predicted)),
                }
    values = [seed_out["f1_mean"] for seed_out in out["seeds"].values()]
    plain_values = [seed_out["f1_plain_mean"] for seed_out in out["seeds"].values()]
    out["over_seeds"] = {
        "f1_mean": float(np.mean(values)),
        "f1_std": float(np.std(values)),
        "f1_plain_mean": float(np.mean(plain_values)),
        "f1_plain_std": float(np.std(plain_values)),
    }
    return out
