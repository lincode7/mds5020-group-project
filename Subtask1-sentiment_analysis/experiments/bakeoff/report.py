"""Render the result CSVs into the markdown tables of tables.md."""

import os

import pandas as pd

from bakeoff.space import (
    CLASSIFIER_GRID,
    CLASSIFIER_LABEL,
    CLASSIFIER_PARAM,
    FEATURES,
    NO_WEIGHT,
    TF_VARIANTS,
)
from bakeoff.text import PREP_LABELS, PREP_STEPS

MILLION = 1_000_000
ARM_LANE = "best of arm"
TOP_LANE = "seed-42 number"


def pct(value):
    return f"{100 * value:.2f}"


def delta(value):
    return f"{100 * value:+.2f}"


def param_text(value):
    return f"{value:g}"


def markdown(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def stage(frame, name):
    return frame[frame["stage"] == name]


def structural(finalists):
    """The anchor and the winner of each structural lane."""
    return finalists[~finalists["lane"].str.startswith((ARM_LANE, TOP_LANE))]


def with_seeds(finalists):
    return finalists[finalists["f1_seeds_mean"].notna()]


def classifier_cell(frame):
    best = frame.sort_values("f1_mean", ascending=False).iloc[0]
    weight = ", balanced" if best["class_weight"] != NO_WEIGHT else ""
    return (
        f"**{pct(best['f1_mean'])}** ({CLASSIFIER_PARAM[best['classifier']]}="
        f"{param_text(best['param'])}{weight})"
    )


def preprocessing_table(frame):
    """Preprocessing against feature arms at the anchor classifier, LinearSVC C=1 without
    class weighting. Stage A holds the single steps, stage C the stacked ones."""
    ladder = frame[
        (frame["classifier"] == "svc")
        & (frame["param"] == 1)
        & (frame["class_weight"] == NO_WEIGHT)
        & (frame["tf"] == "default")
    ]
    # The anchor classifier on the winning preprocessing is in both stage A and stage B.
    ladder = ladder.drop_duplicates(["prep", "features"])
    rows = []
    for prep in PREP_STEPS:
        chosen = ladder[ladder["prep"] == prep].set_index("features")
        if chosen.empty:
            continue
        cells = [PREP_LABELS[prep]]
        for features in FEATURES:
            if features in chosen.index:
                cells.append(pct(chosen.loc[features, "f1_mean"]))
        cells.append(f"**{pct(chosen['f1_mean'].mean())}**")
        rows.append(cells)
    headers = ["preprocessing"] + [FEATURES[name]["label"] for name in FEATURES] + ["mean"]
    return markdown(headers, rows)


def classifier_table(frame):
    """Stage B: the best regularization value of each classifier family on each feature arm."""
    rows = []
    for features in FEATURES:
        group = frame[frame["features"] == features]
        if group.empty:
            continue
        cells = [FEATURES[features]["label"]]
        for family in CLASSIFIER_GRID:
            family_rows = group[group["classifier"] == family]
            cells.append(classifier_cell(family_rows) if not family_rows.empty else "—")
        rows.append(cells)
    headers = ["features"] + [CLASSIFIER_LABEL[family] for family in CLASSIFIER_GRID]
    return markdown(headers, rows)


def regularization_table(frame):
    """Test against training CV Score across the regularization sweep, on the best arm."""
    best_arm = frame.sort_values("f1_mean", ascending=False).iloc[0]["features"]
    rows = []
    for family, params in CLASSIFIER_GRID.items():
        for weight in ((NO_WEIGHT,) if family == "cnb" else (NO_WEIGHT, "balanced")):
            cells = []
            for param in params:
                match = frame[
                    (frame["features"] == best_arm)
                    & (frame["classifier"] == family)
                    & (frame["param"] == param)
                    & (frame["class_weight"] == weight)
                ]
                if match.empty:
                    continue
                row = match.iloc[0]
                cells.append(f"{param_text(param)}: {pct(row['f1_mean'])} / {pct(row['train_f1'])}")
            if cells:
                label = f"{CLASSIFIER_LABEL[family]}{', balanced' if weight != NO_WEIGHT else ''}"
                rows.append([label, " · ".join(cells)])
    headers = [
        "classifier",
        f"{CLASSIFIER_PARAM['svc']} or alpha, then test / training weighted F1",
    ]
    return f"on “{FEATURES[best_arm]['label']}”\n\n" + markdown(headers, rows)


def tf_table(frame):
    """Stage tf: change in CV Score against the default tf-idf settings."""
    rows = []
    for features in FEATURES:
        group = frame[frame["features"] == features]
        if group.empty:
            continue
        cells = [FEATURES[features]["label"]]
        for variant in TF_VARIANTS:
            if variant == "default":
                continue
            for family in ("svc", "lr"):
                match = group[(group["tf"] == variant) & (group["classifier"] == family)]
                if match.empty:
                    continue
                cells.append(delta(match.iloc[0]["f1_mean"] - match.iloc[0]["f1_default"]))
        rows.append(cells)
    headers = ["features"] + [
        f"{variant}, {CLASSIFIER_LABEL[family]}"
        for variant in TF_VARIANTS
        if variant != "default"
        for family in ("svc", "lr")
    ]
    return markdown(headers, rows)


def top_table(frame, count=15):
    # Stage A and stage B both hold the anchor classifier on the winning preprocessing.
    ranked = frame.drop_duplicates("description").sort_values("f1_mean", ascending=False)
    rows = []
    for _, row in ranked.head(count).iterrows():
        rows.append(
            [
                row["description"],
                pct(row["f1_mean"]),
                pct(row["f1_chinese"]),
                pct(row["f1_english"]),
                pct(row["train_f1"]),
                f"{row['artifact_bytes'] / MILLION:.1f}",
            ]
        )
    headers = ["configuration", "CV Score", "Chinese", "no Chinese", "training F1", "Artifact MB"]
    return markdown(headers, rows)


def arms_table(finalists):
    """One row per feature arm: its best configuration, with clean latency."""
    rows = []
    for features, spec in FEATURES.items():
        match = finalists[finalists["features"] == features]
        if match.empty:
            continue
        # The anchor shares the arm's name; the arm's own winner is the row to show.
        own = match[match["lane"] == f"{ARM_LANE}: {spec['label']}"]
        row = (own if not own.empty else match).iloc[0]
        rows.append(
            [
                spec["label"],
                row["description"],
                pct(row["f1_mean"]),
                pct(row["f1_chinese"]),
                pct(row["f1_english"]),
                f"{int(row['n_features']):,}",
                f"{row['fit_seconds']:.2f}",
                f"{row['serve_p50_ms']:.2f}",
                f"{row['serve_p99_ms']:.2f}",
                f"{row['serve_cpu_ms_per_row']:.3f}",
                f"{row['serve_pass_ms_best']:.0f}",
                f"{row['artifact_bytes'] / MILLION:.1f}",
            ]
        )
    headers = [
        "arm",
        "best configuration",
        "CV Score",
        "Chinese",
        "no Chinese",
        "features",
        "train s",
        "p50 ms",
        "p99 ms",
        "CPU ms",
        "2,000 rows ms",
        "Artifact MB",
    ]
    return markdown(headers, rows)


def finalists_table(finalists):
    rows = []
    for _, row in structural(finalists).iterrows():
        rows.append(
            [
                row["lane"],
                row["description"],
                pct(row["f1_mean"]),
                pct(row["f1_chinese"]),
                pct(row["f1_english"]),
                pct(row["within_chinese_f1"]),
                pct(row["within_english_f1"]),
                f"{100 * row['f1_seeds_mean']:.2f} ± {100 * row['f1_seeds_std']:.2f}",
            ]
        )
    headers = [
        "lane",
        "configuration",
        "CV Score",
        "Chinese",
        "no Chinese",
        "Chinese alone",
        "no Chinese alone",
        "CV Score, 5 seeds",
    ]
    note = (
        "Chinese alone / no Chinese alone: CV restricted to that group, trained on that group "
        "only. 5 seeds: mean ± standard deviation of CV Score over CV seeds 42, 1, 2, 3, 4"
    )
    return note + "\n\n" + markdown(headers, rows)


def ranking_table(finalists):
    """Every configuration that got more seeds, by their mean."""
    rows = []
    ranked = with_seeds(finalists).sort_values("f1_seeds_mean", ascending=False)
    for _, row in ranked.iterrows():
        rows.append(
            [
                row["lane"],
                row["description"],
                pct(row["f1_mean"]),
                f"**{100 * row['f1_seeds_mean']:.2f}** ± {100 * row['f1_seeds_std']:.2f}",
                pct(row["f1_chinese"]),
                pct(row["f1_english"]),
                pct(row["f1_threshold_nested"]),
            ]
        )
    headers = [
        "lane",
        "configuration",
        "CV Score, seed 42",
        "CV Score, 5 seeds",
        "Chinese",
        "no Chinese",
        "threshold chosen on 4 folds",
    ]
    return markdown(headers, rows)


def paired_table(seeds, finalists):
    """Difference against the best lane winner on each seed, in points of CV Score."""
    table = seeds.pivot(index="lane", columns="seed", values="f1_mean")
    reference = (
        structural(finalists).sort_values("f1_seeds_mean", ascending=False).iloc[0]["lane"]
    )
    rows = []
    for lane, row in table.iterrows():
        difference = 100 * (row - table.loc[reference])
        rows.append(
            [
                lane,
                f"{difference.mean():+.2f} ± {difference.std():.2f}",
                f"{int((difference > 0).sum())} of {len(difference)}",
            ]
        )
    headers = ["lane", "difference", "seeds ahead"]
    return f"reference: {reference}\n\n" + markdown(headers, rows)


def cost_table(finalists):
    rows = []
    for _, row in structural(finalists).iterrows():
        memory = first = "—"
        if pd.notna(row.get("rss_loaded_bytes")):
            memory = (
                f"{row['rss_loaded_bytes'] / MILLION:.0f} → {row['rss_warm_bytes'] / MILLION:.0f}"
            )
            first = f"{row['first_request_ms']:.1f} / {row['chinese_request_ms']:.1f}"
        calibrated = "—"
        if pd.notna(row.get("calibrated_p50_ms")):
            calibrated = (
                f"{row['calibrated_p50_ms']:.2f} / {row['calibrated_p99_ms']:.2f}, "
                f"{row['calibrated_artifact_bytes'] / MILLION:.1f} MB, "
                f"{int(row['calibrated_label_disagreements'])} label clashes"
            )
        rows.append(
            [
                row["lane"],
                f"{int(row['n_features']):,}",
                f"{row['fit_seconds']:.2f}",
                f"{row['serve_p50_ms']:.2f}",
                f"{row['serve_p99_ms']:.2f}",
                f"{row['serve_cpu_ms_per_row']:.3f}",
                f"{row['serve_pass_ms_best']:.0f}",
                f"{row['artifact_bytes'] / MILLION:.1f}",
                memory,
                first,
                calibrated,
                f"{row['load_percent']:.0f}",
            ]
        )
    headers = [
        "lane",
        "features",
        "train s",
        "serving p50 ms",
        "serving p99 ms",
        "serving CPU ms",
        "2,000 rows ms",
        "Artifact MB",
        "RSS MB loaded → warm",
        "first request ms, English / Chinese",
        "calibrated p50 / p99 ms, MB",
        "CPU load %",
    ]
    note = (
        "serving is predict_proba where the classifier has one and decision_function for "
        "LinearSVC: single-row calls alone on the machine, 5 passes of 2,000; p50 and p99 "
        "come from each row's fastest pass, CPU ms from the leanest pass. RSS and first "
        "request come from a fresh interpreter on Windows: resident memory with the Artifact "
        "loaded, and after one English and one Chinese request have triggered every lazy "
        "import (NLTK for a stemmer, jieba's dictionary for segmentation). calibrated is "
        "CalibratedClassifierCV(sigmoid, cv=5) around a LinearSVC finalist: one whole "
        "pipeline per fold, so six text transforms per request; label clashes counts "
        "training rows where its predict and predict_proba disagree"
    )
    return note + "\n\n" + markdown(headers, rows)


def controls_table(controls):
    names = list(dict.fromkeys(controls["control"]))
    rows = []
    for lane, group in controls.groupby("lane", sort=False):
        by_name = group.set_index("control")["f1_mean"]
        rows.append([lane] + [pct(by_name[name]) for name in names])
    headers = ["lane"] + names
    return markdown(headers, rows)


def seeds_table(seeds):
    rows = []
    seed_values = sorted(seeds["seed"].unique())
    for lane, group in seeds.groupby("lane", sort=False):
        by_seed = group.set_index("seed")["f1_mean"]
        rows.append([lane] + [pct(by_seed[seed]) for seed in seed_values])
    headers = ["lane"] + [f"seed {seed}" for seed in seed_values]
    return markdown(headers, rows)


def write_tables(results_dir):
    frame = pd.read_csv(os.path.join(results_dir, "grid.csv"))
    stage_b, stage_tf = stage(frame, "B"), stage(frame, "tf").copy()
    # Each tf switch is compared with the default setting of the same classifier on the same arm.
    defaults = stage_b[(stage_b["param"] == 1) & (stage_b["class_weight"] == NO_WEIGHT)].set_index(
        ["features", "classifier"]
    )["f1_mean"]
    keys = list(zip(stage_tf["features"], stage_tf["classifier"]))
    stage_tf["f1_default"] = [
        defaults.loc[key] if key in defaults.index else float("nan") for key in keys
    ]
    stage_tf = stage_tf.dropna(subset=["f1_default"])
    prep = stage_b["prep"].iloc[0]

    sections = [
        "## Preprocessing against features (LinearSVC C=1, no class weighting)",
        "cells are CV Score, the mean of fold-level weighted F1 over 5 folds; the single "
        "steps come from stage A, the stacked ones from stage C\n\n" + preprocessing_table(frame),
        "## Classifiers (stage B)",
        f"all at preprocessing “{prep}”; cells are the best CV Score over the regularization "
        "sweep, with the value that gave it\n\n" + classifier_table(stage_b),
        "## Regularization",
        regularization_table(stage_b),
        "## tf-idf switches",
        f"all at preprocessing “{prep}”; cells are the change in CV Score against the default "
        "setting\n\n" + tf_table(stage_tf),
        "## Top configurations on the grid (seed 42)",
        top_table(frame),
    ]
    finalists_path = os.path.join(results_dir, "finalists.csv")
    if os.path.exists(finalists_path):
        finalists = pd.read_csv(finalists_path)
        controls = pd.read_csv(os.path.join(results_dir, "finalist_controls.csv"))
        seeds = pd.read_csv(os.path.join(results_dir, "finalist_seeds.csv"))
        sections += [
            "## Ranked over five CV seeds",
            "the lane winners and the best eight of the grid; CV Score per seed 42 and over "
            "five seeds\n\n" + ranking_table(finalists),
            paired_table(seeds, finalists),
            "## Feature arms",
            "the best configuration of each arm; latency measured alone on the machine\n\n"
            + arms_table(finalists),
            "## Finalists",
            finalists_table(finalists),
            "## What the finalists cost",
            cost_table(finalists),
            "## CV Score per seed",
            seeds_table(seeds),
            "## Under the controls",
            "cells are CV Score\n\n" + controls_table(controls),
        ]
    with open(os.path.join(results_dir, "tables.md"), "w", encoding="utf-8") as handle:
        handle.write("\n\n".join(sections) + "\n")
