"""Throwaway check: does sentiment/ reproduce the bakeoff's locked Pipeline?

    python -I -X utf8 check_port.py <subtask dir> <experiments dir> <xlsx> <bakeoff pkl> <host-trained dir>
"""

import os
import pickle
import sys

subtask, experiments, xlsx, bakeoff_pkl, trained_dir = sys.argv[1:6]
sys.path.insert(0, subtask)
sys.path.insert(0, experiments)

import numpy as np

from bakeoff import text as btext
from bakeoff.calibration import answers, build_calibrated
from bakeoff.evaluate import load_data, replay_indices
from sentiment import pipeline as spipeline
from sentiment import text as stext
from sentiment.train import cross_validate

data = load_data(xlsx)
replay = data.texts[replay_indices(len(data))]
btext.warm_jieba()
stext.warm()

# 1. Same text out of both preprocessors, on every training row.
theirs = btext.TextPreprocessor(btext.PREP_STEPS["drop_porter"] + ("jieba",)).transform(data.texts)
ours = stext.TextPreprocessor().transform(data.texts)
print("preprocessing: rows that differ =", int((ours != theirs).sum()), "of", len(ours))

# 2. Fresh fits: the bakeoff's constructor against ours.
theirs_model = build_calibrated(
    dict(prep="drop_porter", features="u12jr+c25", classifier="svc", param=1, class_weight="none", tf="default")
)
theirs_model.fit(data.texts, data.labels)
ours_model = spipeline.build_pipeline()
ours_model.fit(data.texts, data.labels)
labels_a, positive_a = answers(theirs_model, replay)
labels_b, prob_b = spipeline.answer_many(ours_model, replay)
positive_b = np.where(labels_b == 1, prob_b, 1 - prob_b)
print(
    "fresh fits on Replay Set: labels that differ =",
    int((labels_a != labels_b).sum()),
    ", largest probability difference =",
    float(np.abs(np.asarray(positive_a) - positive_b).max()),
)
print(
    "bytes: bakeoff",
    len(pickle.dumps(theirs_model)),
    ", sentiment",
    len(pickle.dumps(ours_model)),
)

# 3. The Artifact train.py wrote, against the bakeoff's.
with open(os.path.join(trained_dir, "sentiment_pipeline.pkl"), "rb") as handle:
    trained = pickle.load(handle)
with open(bakeoff_pkl, "rb") as handle:
    bakeoff = pickle.load(handle)
labels_c, positive_c = answers(bakeoff, replay)
labels_d, prob_d = spipeline.answer_many(trained, replay)
positive_d = np.where(labels_d == 1, prob_d, 1 - prob_d)
print(
    "train.py Artifact vs bakeoff Artifact on Replay Set: labels that differ =",
    int((labels_c != labels_d).sum()),
    ", largest probability difference =",
    float(np.abs(np.asarray(positive_c) - positive_d).max()),
)

# 4. CV Score of train.py's cross_validate.
folds = cross_validate(data.texts, data.labels)
scores = [fold["f1_weighted"] for fold in folds]
print("train.py CV Score:", repr(float(np.mean(scores))), "folds:", scores)
print("bakeoff seed 42   : 0.8463558164093543")
