## Preprocessing against features (LinearSVC C=1, no class weighting)

cells are CV Score, the mean of fold-level weighted F1 over 5 folds; the single steps come from stage A, the stacked ones from stage C

| preprocessing | word 1-gram | word 1-2 gram | word 1-3 gram, min_df 2 | jieba + word 1-gram, default pattern | jieba + word 1-gram, relaxed pattern | jieba + word 1-2 gram, relaxed pattern | char_wb 2-4 gram | char_wb 2-5 gram | char 2-5 gram | jieba + char_wb 2-5 gram | word 1-2 gram + char_wb 2-5 gram | jieba + word 1-2 gram + char_wb 2-5 gram | jieba + word 1-2 gram + char_wb 2-4 gram | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 75.37 | 75.26 | 74.74 | 82.43 | 82.66 | 82.41 | 82.17 | 82.80 | 82.31 | 83.45 | 82.55 | 83.84 | 83.70 | **81.05** |
| basic cleaning | 75.37 | 75.26 | 74.74 | 82.43 | 82.66 | 82.39 | 82.18 | 82.80 | 82.32 | 83.45 | 82.56 | 83.86 | 83.70 | **81.06** |
| + numbers as placeholder | 77.87 | 77.75 | 77.33 | 82.88 | 83.11 | 82.60 | 82.66 | 83.23 | 82.98 | 83.59 | 83.51 | 84.14 | 84.00 | **81.97** |
| + numbers dropped | 77.94 | 77.68 | 77.61 | 82.85 | 83.02 | 82.99 | 82.58 | 83.30 | 83.28 | 83.54 | 83.59 | 84.34 | 84.20 | **82.07** |
| + digits zeroed | 77.26 | 76.88 | 76.77 | 82.66 | 83.03 | 82.24 | 82.76 | 83.27 | 82.81 | 83.38 | 83.28 | 84.06 | 83.88 | **81.71** |
| + Porter stemming | 76.67 | 76.53 | 75.77 | 83.69 | 83.76 | 83.59 | 82.34 | 82.52 | 82.22 | 83.36 | 82.38 | 83.81 | 83.73 | **81.57** |
| + WordNet lemmatization | 76.20 | 76.27 | 75.72 | 83.09 | 83.26 | 83.51 | 82.12 | 82.28 | 82.40 | 82.93 | 82.70 | 83.86 | 83.84 | **81.40** |
| + stop words dropped, negations kept | 74.07 | 74.02 | 74.01 | 81.30 | 81.53 | 80.85 | 81.30 | 81.69 | 81.88 | 82.27 | 81.85 | 82.84 | 82.72 | **80.03** |
| + all stop words dropped | 73.93 | 74.01 | 73.86 | 81.08 | 81.37 | 80.83 | 81.20 | 81.64 | 81.68 | 82.24 | 81.68 | 82.66 | 82.79 | **79.92** |
| + numbers dropped, Porter stemming | 79.07 | 78.75 | 78.47 | 83.97 | 83.97 | 83.97 | 83.04 | 83.29 | 83.32 | 83.47 | 83.79 | 84.63 | 84.46 | **82.63** |
| + numbers dropped, WordNet lemmatization | 78.85 | 78.71 | 78.16 | 83.78 | 83.86 | 83.78 | 82.90 | 83.14 | 83.14 | 83.34 | 83.49 | 84.13 | 84.12 | **82.42** |

## Classifiers (stage B)

all at preprocessing “drop”; cells are the best CV Score over the regularization sweep, with the value that gave it

| features | LinearSVC | LogisticRegression | SGDClassifier(log_loss) | ComplementNB |
|---|---|---|---|---|
| word 1-gram | **78.39** (C=1, balanced) | **78.24** (C=10, balanced) | **78.03** (alpha=0.0001, balanced) | **76.04** (alpha=0.3) |
| word 1-2 gram | **78.44** (C=1, balanced) | **77.92** (C=10, balanced) | **78.27** (alpha=1e-05, balanced) | **76.19** (alpha=0.3) |
| word 1-3 gram, min_df 2 | **77.61** (C=1) | **77.09** (C=10) | **76.95** (alpha=0.0001, balanced) | **75.29** (alpha=1) |
| jieba + word 1-gram, default pattern | **82.89** (C=1, balanced) | **82.72** (C=10, balanced) | **82.70** (alpha=0.0001, balanced) | **81.16** (alpha=0.3) |
| jieba + word 1-gram, relaxed pattern | **83.02** (C=1) | **82.97** (C=10, balanced) | **82.77** (alpha=0.0001, balanced) | **81.16** (alpha=0.3) |
| jieba + word 1-2 gram, relaxed pattern | **83.33** (C=1, balanced) | **82.97** (C=10, balanced) | **83.26** (alpha=1e-05, balanced) | **81.49** (alpha=0.1) |
| char_wb 2-4 gram | **83.33** (C=0.3, balanced) | **83.23** (C=10, balanced) | **82.89** (alpha=1e-05, balanced) | **80.51** (alpha=0.1) |
| char_wb 2-5 gram | **83.75** (C=0.3, balanced) | **83.61** (C=3, balanced) | **83.36** (alpha=0.0001, balanced) | **80.88** (alpha=0.1) |
| char 2-5 gram | **83.45** (C=0.3, balanced) | **83.68** (C=10, balanced) | **83.21** (alpha=1e-05, balanced) | **81.12** (alpha=0.1) |
| jieba + char_wb 2-5 gram | **83.81** (C=0.3, balanced) | **83.79** (C=3, balanced) | **83.57** (alpha=0.0001, balanced) | **80.89** (alpha=0.1) |
| word 1-2 gram + char_wb 2-5 gram | **83.84** (C=0.3, balanced) | **84.03** (C=10, balanced) | **83.79** (alpha=0.0001, balanced) | **81.92** (alpha=0.1) |
| jieba + word 1-2 gram + char_wb 2-5 gram | **84.34** (C=1) | **84.34** (C=3, balanced) | **84.42** (alpha=0.0001, balanced) | **82.23** (alpha=0.1) |
| jieba + word 1-2 gram + char_wb 2-4 gram | **84.40** (C=0.3, balanced) | **84.35** (C=3, balanced) | **84.19** (alpha=0.0001, balanced) | **81.76** (alpha=0.1) |

## Regularization

on “jieba + word 1-2 gram + char_wb 2-5 gram”

| classifier | C or alpha, then test / training weighted F1 |
|---|---|
| LinearSVC | 0.1: 81.94 / 95.06 · 0.3: 83.62 / 99.11 · 1: 84.34 / 99.73 · 3: 84.15 / 99.79 · 10: 83.97 / 99.80 |
| LinearSVC, balanced | 0.1: 84.01 / 96.51 · 0.3: 84.28 / 98.93 · 1: 84.33 / 99.67 · 3: 84.09 / 99.76 · 10: 84.02 / 99.80 |
| LogisticRegression | 0.1: 62.60 / 63.89 · 0.3: 75.08 / 82.70 · 1: 81.74 / 95.00 · 3: 83.13 / 98.90 · 10: 83.80 / 99.70 |
| LogisticRegression, balanced | 0.1: 80.54 / 89.57 · 0.3: 82.64 / 93.13 · 1: 84.09 / 96.50 · 3: 84.34 / 98.79 · 10: 84.32 / 99.59 |
| SGDClassifier(log_loss) | 1e-06: 83.19 / 99.78 · 1e-05: 83.72 / 99.75 · 0.0001: 82.87 / 98.32 · 0.001: 71.05 / 75.98 |
| SGDClassifier(log_loss), balanced | 1e-06: 83.17 / 99.78 · 1e-05: 84.34 / 99.74 · 0.0001: 84.42 / 98.29 · 0.001: 81.88 / 91.88 |
| ComplementNB | 0.1: 82.23 / 97.51 · 0.3: 79.46 / 95.67 · 1: 70.56 / 80.97 |

## tf-idf switches

all at preprocessing “drop”; cells are the change in CV Score against the default setting

| features | sublinear, LinearSVC | sublinear, LogisticRegression | binary, LinearSVC | binary, LogisticRegression | noidf, LinearSVC | noidf, LogisticRegression | min_df2, LinearSVC | min_df2, LogisticRegression | case, LinearSVC | case, LogisticRegression |
|---|---|---|---|---|---|---|---|---|---|---|
| word 1-gram | +0.01 | +0.15 | +0.06 | +0.31 | -0.29 | -0.84 | -0.55 | +0.92 | -0.75 | -0.66 |
| word 1-2 gram | -0.01 | +0.07 | +0.12 | +0.19 | -0.26 | +0.77 | -0.13 | +3.23 | -0.47 | -0.46 |
| word 1-3 gram, min_df 2 | -0.15 | -0.01 | -0.07 | +0.15 | -0.08 | -0.75 | +0.00 | +0.00 | -0.72 | -0.42 |
| jieba + word 1-gram, default pattern | +0.02 | +0.32 | -0.08 | +0.43 | -0.18 | -0.69 | -0.34 | +0.82 | -0.64 | -0.53 |
| jieba + word 1-gram, relaxed pattern | +0.01 | +0.09 | +0.07 | +0.14 | -0.25 | -1.15 | -0.26 | +0.47 | -0.68 | -0.57 |
| jieba + word 1-2 gram, relaxed pattern | +0.08 | +0.05 | -0.01 | +0.11 | -0.50 | +0.88 | -0.06 | +3.08 | -0.52 | -0.48 |
| word 1-2 gram + char_wb 2-5 gram | +0.01 | +0.13 | -0.13 | -0.14 | -0.36 | -0.88 | +0.31 | +0.76 | -0.42 | -0.28 |
| jieba + word 1-2 gram + char_wb 2-5 gram | +0.11 | -0.16 | +0.25 | -0.04 | -0.66 | -1.02 | -0.27 | +0.33 | -0.52 | -0.37 |
| jieba + word 1-2 gram + char_wb 2-4 gram | +0.03 | +0.12 | +0.15 | +0.28 | -0.60 | -0.80 | -0.38 | +0.55 | -0.63 | -0.10 |

## Top configurations on the grid (seed 42)

| configuration | CV Score | Chinese | no Chinese | training F1 | Artifact MB |
|---|---|---|---|---|---|
| drop_porter, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=1, tf:binary | 84.64 | 90.48 | 82.40 | 99.76 | 2.8 |
| drop_porter, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=1 | 84.63 | 90.09 | 82.54 | 99.71 | 2.8 |
| drop, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=1, tf:binary | 84.59 | 90.49 | 82.34 | 99.76 | 3.0 |
| drop_porter, jieba + word 1-2 gram + char_wb 2-4 gram, LinearSVC C=1, balanced | 84.57 | 89.62 | 82.66 | 99.64 | 2.5 |
| drop_porter, jieba + word 1-2 gram, relaxed pattern, LinearSVC C=1, balanced | 84.55 | 89.58 | 82.63 | 99.63 | 1.8 |
| drop_lemma, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=0.3, balanced | 84.48 | 89.73 | 82.50 | 98.87 | 2.9 |
| drop_porter, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=0.3, balanced | 84.47 | 89.78 | 82.46 | 98.81 | 2.8 |
| drop_porter, jieba + word 1-2 gram + char_wb 2-4 gram, LinearSVC C=1 | 84.46 | 90.04 | 82.32 | 99.70 | 2.5 |
| drop, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=1, tf:sublinear | 84.45 | 90.38 | 82.18 | 99.74 | 3.0 |
| drop_porter, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=1, balanced | 84.44 | 89.68 | 82.46 | 99.65 | 2.8 |
| drop_porter, jieba + word 1-2 gram + char_wb 2-4 gram, LinearSVC C=1, tf:binary | 84.43 | 90.31 | 82.19 | 99.75 | 2.5 |
| drop_lemma, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=1, tf:binary | 84.42 | 90.49 | 82.10 | 99.75 | 2.9 |
| drop, jieba + word 1-2 gram + char_wb 2-5 gram, SGDClassifier(log_loss) alpha=0.0001, balanced | 84.42 | 89.41 | 82.53 | 98.29 | 3.0 |
| drop_porter, jieba + word 1-2 gram + char_wb 2-4 gram, LinearSVC C=0.3, balanced | 84.41 | 89.67 | 82.43 | 98.75 | 2.5 |
| drop, jieba + word 1-2 gram + char_wb 2-4 gram, LinearSVC C=0.3, balanced | 84.40 | 89.72 | 82.40 | 98.84 | 2.7 |

## Ranked over five CV seeds

the lane winners and the best eight of the grid; CV Score per seed 42 and over five seeds

| lane | configuration | CV Score, seed 42 | CV Score, 5 seeds | Chinese | no Chinese | threshold chosen on 4 folds |
|---|---|---|---|---|---|---|
| seed-42 number 6 | drop_lemma, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=0.3, balanced | 84.48 | **84.65** ± 0.12 | 89.73 | 82.50 | 84.14 |
| seed-42 number 7 | drop_porter, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=0.3, balanced | 84.47 | **84.63** ± 0.19 | 89.78 | 82.46 | 84.31 |
| word and character features | drop_porter, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=1, tf:binary | 84.64 | **84.57** ± 0.28 | 90.48 | 82.40 | 84.47 |
| seed-42 number 3 | drop, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=1, tf:binary | 84.59 | **84.47** ± 0.31 | 90.49 | 82.34 | 84.32 |
| seed-42 number 2 | drop_porter, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=1 | 84.63 | **84.44** ± 0.32 | 90.09 | 82.54 | 84.68 |
| word features only | drop_porter, jieba + word 1-2 gram, relaxed pattern, LinearSVC C=1, balanced | 84.55 | **84.44** ± 0.23 | 89.58 | 82.63 | 84.39 |
| classifier with its own probability | drop, jieba + word 1-2 gram + char_wb 2-5 gram, SGDClassifier(log_loss) alpha=0.0001, balanced | 84.42 | **84.32** ± 0.12 | 89.41 | 82.53 | 84.19 |
| seed-42 number 8 | drop_porter, jieba + word 1-2 gram + char_wb 2-4 gram, LinearSVC C=1 | 84.46 | **84.31** ± 0.39 | 90.04 | 82.32 | 84.43 |
| character features only | drop_porter, jieba + char_wb 2-5 gram, LinearSVC C=0.3, balanced | 83.83 | **83.80** ± 0.14 | 89.08 | 81.87 | 83.66 |
| anchor baseline | raw, word 1-gram, LinearSVC C=1 | 75.37 | **74.71** ± 0.35 | 59.95 | 80.41 | 75.31 |

reference: word and character features

| lane | difference | seeds ahead |
|---|---|---|
| anchor baseline | -9.86 ± 0.40 | 0 of 5 |
| character features only | -0.77 ± 0.20 | 0 of 5 |
| classifier with its own probability | -0.25 ± 0.19 | 1 of 5 |
| seed-42 number 2 | -0.12 ± 0.10 | 0 of 5 |
| seed-42 number 3 | -0.10 ± 0.25 | 2 of 5 |
| seed-42 number 6 | +0.08 ± 0.27 | 3 of 5 |
| seed-42 number 7 | +0.06 ± 0.19 | 4 of 5 |
| seed-42 number 8 | -0.26 ± 0.16 | 0 of 5 |
| word and character features | +0.00 ± 0.00 | 0 of 5 |
| word features only | -0.13 ± 0.10 | 1 of 5 |

## Feature arms

the best configuration of each arm; latency measured alone on the machine

| arm | best configuration | CV Score | Chinese | no Chinese | features | train s | p50 ms | p99 ms | CPU ms | 2,000 rows ms | Artifact MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| word 1-gram | drop_porter, word 1-gram, LinearSVC C=0.3, balanced | 79.44 | 70.91 | 82.27 | 10,406 | 0.12 | 0.25 | 0.29 | 0.281 | 579 | 0.4 |
| word 1-2 gram | drop_porter, word 1-2 gram, LinearSVC C=1, balanced | 79.42 | 70.28 | 82.53 | 49,044 | 0.19 | 0.26 | 0.32 | 0.305 | 632 | 1.7 |
| word 1-3 gram, min_df 2 | drop_porter, word 1-3 gram, min_df 2, LinearSVC C=1, tf:binary | 78.61 | 68.43 | 82.00 | 14,540 | 0.21 | 0.27 | 0.33 | 0.305 | 621 | 0.5 |
| jieba + word 1-gram, default pattern | drop_porter, jieba + word 1-gram, default pattern, LinearSVC C=1, tf:binary | 84.02 | 88.94 | 82.15 | 10,820 | 0.20 | 0.26 | 0.36 | 0.312 | 630 | 0.3 |
| jieba + word 1-gram, relaxed pattern | drop_porter, jieba + word 1-gram, relaxed pattern, LinearSVC C=0.3, balanced | 84.15 | 89.30 | 82.22 | 11,290 | 0.21 | 0.26 | 0.36 | 0.297 | 652 | 0.3 |
| jieba + word 1-2 gram, relaxed pattern | drop_porter, jieba + word 1-2 gram, relaxed pattern, LinearSVC C=1, balanced | 84.55 | 89.58 | 82.63 | 56,818 | 0.34 | 0.27 | 0.38 | 0.320 | 663 | 1.8 |
| char_wb 2-4 gram | drop, char_wb 2-4 gram, LinearSVC C=0.3, balanced | 83.33 | 88.97 | 81.22 | 29,036 | 0.47 | 0.30 | 0.43 | 0.328 | 699 | 0.8 |
| char_wb 2-5 gram | drop, char_wb 2-5 gram, LinearSVC C=0.3, balanced | 83.75 | 88.92 | 81.82 | 45,364 | 0.59 | 0.31 | 0.46 | 0.359 | 748 | 1.3 |
| char 2-5 gram | drop, char 2-5 gram, LogisticRegression C=10, balanced | 83.68 | 88.99 | 81.65 | 75,728 | 0.92 | 0.33 | 0.54 | 0.375 | 775 | 2.1 |
| jieba + char_wb 2-5 gram | drop_porter, jieba + char_wb 2-5 gram, LinearSVC C=0.3, balanced | 83.83 | 89.08 | 81.87 | 36,163 | 0.58 | 0.32 | 0.45 | 0.336 | 754 | 1.0 |
| word 1-2 gram + char_wb 2-5 gram | drop_porter, word 1-2 gram + char_wb 2-5 gram, LinearSVC C=1, balanced | 84.03 | 87.55 | 82.72 | 90,505 | 0.74 | 0.61 | 0.81 | 0.703 | 1444 | 2.8 |
| jieba + word 1-2 gram + char_wb 2-5 gram | drop_porter, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=1, tf:binary | 84.64 | 90.48 | 82.40 | 92,981 | 0.76 | 0.64 | 0.82 | 0.742 | 1501 | 2.8 |
| jieba + word 1-2 gram + char_wb 2-4 gram | drop_porter, jieba + word 1-2 gram + char_wb 2-4 gram, LinearSVC C=1, balanced | 84.57 | 89.62 | 82.66 | 81,539 | 0.73 | 0.63 | 0.78 | 0.703 | 1493 | 2.5 |

## Finalists

Chinese alone / no Chinese alone: CV restricted to that group, trained on that group only. 5 seeds: mean ± standard deviation of CV Score over CV seeds 42, 1, 2, 3, 4

| lane | configuration | CV Score | Chinese | no Chinese | Chinese alone | no Chinese alone | CV Score, 5 seeds |
|---|---|---|---|---|---|---|---|
| anchor baseline | raw, word 1-gram, LinearSVC C=1 | 75.37 | 59.95 | 80.41 | 59.70 | 79.12 | 74.71 ± 0.35 |
| word features only | drop_porter, jieba + word 1-2 gram, relaxed pattern, LinearSVC C=1, balanced | 84.55 | 89.58 | 82.63 | 89.50 | 82.25 | 84.44 ± 0.23 |
| character features only | drop_porter, jieba + char_wb 2-5 gram, LinearSVC C=0.3, balanced | 83.83 | 89.08 | 81.87 | 89.77 | 81.41 | 83.80 ± 0.14 |
| word and character features | drop_porter, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=1, tf:binary | 84.64 | 90.48 | 82.40 | 90.28 | 82.02 | 84.57 ± 0.28 |
| classifier with its own probability | drop, jieba + word 1-2 gram + char_wb 2-5 gram, SGDClassifier(log_loss) alpha=0.0001, balanced | 84.42 | 89.41 | 82.53 | 90.37 | 82.31 | 84.32 ± 0.12 |

## What the finalists cost

serving is predict_proba where the classifier has one and decision_function for LinearSVC: single-row calls alone on the machine, 5 passes of 2,000; p50 and p99 come from each row's fastest pass, CPU ms from the leanest pass. RSS and first request come from a fresh interpreter on Windows: resident memory with the Artifact loaded, and after one English and one Chinese request have triggered every lazy import (NLTK for a stemmer, jieba's dictionary for segmentation). calibrated is CalibratedClassifierCV(sigmoid, cv=5) around a LinearSVC finalist: one whole pipeline per fold, so six text transforms per request; label clashes counts training rows where its predict and predict_proba disagree

| lane | features | train s | serving p50 ms | serving p99 ms | serving CPU ms | 2,000 rows ms | Artifact MB | RSS MB loaded → warm | first request ms, English / Chinese | calibrated p50 / p99 ms, MB | CPU load % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| anchor baseline | 14,784 | 0.06 | 0.24 | 0.27 | 0.273 | 552 | 0.5 | 138 → 138 | 0.8 / 0.5 | 2.43 / 4.75, 2.1 MB, 0 label clashes | 27 |
| word features only | 56,818 | 0.34 | 0.27 | 0.38 | 0.320 | 663 | 1.8 | 144 → 224 | 150.5 / 312.1 | 2.73 / 5.16, 7.6 MB, 0 label clashes | 20 |
| character features only | 36,163 | 0.58 | 0.32 | 0.45 | 0.336 | 754 | 1.0 | 141 → 220 | 152.9 / 318.7 | 3.08 / 5.36, 4.3 MB, 0 label clashes | 2 |
| word and character features | 92,981 | 0.76 | 0.64 | 0.82 | 0.742 | 1501 | 2.8 | 149 → 228 | 155.6 / 309.6 | 5.01 / 8.43, 11.8 MB, 0 label clashes | 6 |
| classifier with its own probability | 100,537 | 0.75 | 0.64 | 0.83 | 0.734 | 1517 | 3.0 | 150 → 211 | 1.6 / 313.4 | — | 2 |

## CV Score per seed

| lane | seed 1 | seed 2 | seed 3 | seed 4 | seed 42 |
|---|---|---|---|---|---|
| anchor baseline | 74.59 | 74.72 | 74.53 | 74.34 | 75.37 |
| word features only | 84.72 | 84.37 | 84.50 | 84.05 | 84.55 |
| character features only | 83.94 | 83.91 | 83.74 | 83.55 | 83.83 |
| word and character features | 84.86 | 84.59 | 84.72 | 84.04 | 84.64 |
| classifier with its own probability | 84.39 | 84.35 | 84.34 | 84.08 | 84.42 |
| seed-42 number 2 | 84.83 | 84.39 | 84.49 | 83.87 | 84.63 |
| seed-42 number 3 | 84.95 | 84.54 | 84.19 | 84.08 | 84.59 |
| seed-42 number 6 | 84.80 | 84.62 | 84.76 | 84.57 | 84.48 |
| seed-42 number 7 | 84.93 | 84.60 | 84.75 | 84.40 | 84.47 |
| seed-42 number 8 | 84.83 | 84.18 | 84.41 | 83.64 | 84.46 |

## Under the controls

cells are CV Score

| lane | training folds: none | training folds: dedup_same | training folds: dedup_conflict | folds split by text | Chinese rows only | English rows only |
|---|---|---|---|---|---|---|
| anchor baseline | 75.37 | 75.22 | 75.30 | 74.35 | 59.70 | 79.12 |
| word features only | 84.55 | 84.49 | 84.66 | 84.56 | 89.50 | 82.25 |
| character features only | 83.83 | 83.81 | 83.81 | 83.42 | 89.77 | 81.41 |
| word and character features | 84.64 | 84.60 | 84.64 | 84.22 | 90.28 | 82.02 |
| classifier with its own probability | 84.42 | 84.15 | 84.35 | 83.97 | 90.37 | 82.31 |
| seed-42 number 2 | 84.63 | 84.57 | 84.57 | 84.29 | 89.99 | 81.70 |
| seed-42 number 3 | 84.59 | 84.54 | 84.75 | 84.28 | 90.33 | 81.86 |
| seed-42 number 6 | 84.48 | 84.42 | 84.60 | 84.31 | 90.20 | 82.11 |
| seed-42 number 7 | 84.47 | 84.39 | 84.50 | 84.51 | 90.25 | 82.23 |
| seed-42 number 8 | 84.46 | 84.38 | 84.51 | 83.91 | 89.98 | 81.66 |
