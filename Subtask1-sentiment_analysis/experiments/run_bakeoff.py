"""Linear-model bakeoff for the MDS5020 Subtask 1 sentiment pipeline.

Stages, in order:

  A   preprocessing ladder x feature arms, at the anchor classifier LinearSVC(C=1)
  B   every feature arm x every classifier and regularization value, with and without
      class weighting, at the number handling that did best in A
  tf  tf-idf switches (sublinear tf, binary tf, no idf, min_df 2, no lowercasing)
  C   the number treatment that did best in A stacked with stemming or lemmatization
  F   finalists: the best of each structural lane gets everything (more CV seeds, the
      controls, clean latency, memory); the best of each arm gets clean latency; the
      best eight by grid CV Score get more CV seeds

Results land in --out as CSV and JSON. tables.md holds the rendered tables.
"""

import argparse
import importlib.metadata as metadata
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from datetime import datetime

# One BLAS thread per process: the service will be configured the same way, and it keeps
# parallel workers from oversubscribing the CPU.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves it off sys.path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.calibration import CalibratedClassifierCV
from threadpoolctl import threadpool_limits

from bakeoff import text
from bakeoff.evaluate import (
    DEDUP_RULES,
    FOLDS,
    REPLAY_SEED,
    REPLAY_SIZE,
    as_config,
    cross_validate,
    evaluate_config,
    latency_summary,
    load_data,
    replay_indices,
    score_kind,
    summarize_cv,
    threshold_analysis,
    time_predictions,
)
from bakeoff.report import write_tables
from bakeoff.space import (
    CHAR_ONLY,
    CLASSIFIER_GRID,
    COMBO_CLASSIFIERS,
    DEFAULT_PARAM,
    FEATURES,
    NO_WEIGHT,
    TF_VARIANTS,
    UNION,
    WORD_ONLY,
    build_pipeline,
    count_features,
    describe,
)

HERE = os.path.dirname(os.path.abspath(__file__))
LADDER = ("raw", "clean", "mask", "drop", "zero", "porter", "lemma", "stop_neg", "stop_all")
NUMBER_HANDLING = ("clean", "mask", "drop", "zero")
STEMMERS = ("porter", "lemma")
SEEDS = (42, 1, 2, 3, 4)
TOP_COUNT = 8
# The lane winners differ in structure rather than being near-identical variants of one leader.
LANES = (
    ("word features only", lambda frame: frame["features"].isin(WORD_ONLY)),
    ("character features only", lambda frame: frame["features"].isin(CHAR_ONLY)),
    ("word and character features", lambda frame: frame["features"].isin(UNION)),
    ("classifier with its own probability", lambda frame: frame["classifier"] != "svc"),
    ("best overall", lambda frame: slice(None, None)),
)
LANE, ARM, TOP = "lane", "arm", "top"


def stage_a_configs():
    return [
        dict(
            stage="A",
            prep=prep,
            features=features,
            classifier="svc",
            param=1,
            class_weight=NO_WEIGHT,
            tf="default",
        )
        for prep in LADDER
        for features in FEATURES
    ]


def stage_b_configs(prep):
    configs = []
    for features in FEATURES:
        for family, params in CLASSIFIER_GRID.items():
            for param in params:
                weights = (NO_WEIGHT,) if family == "cnb" else (NO_WEIGHT, "balanced")
                for weight in weights:
                    configs.append(
                        dict(
                            stage="B",
                            prep=prep,
                            features=features,
                            classifier=family,
                            param=param,
                            class_weight=weight,
                            tf="default",
                        )
                    )
        if any(v["analyzer"] == "word" for v in FEATURES[features]["vectorizers"]):
            for tf in TF_VARIANTS:
                if tf != "default":
                    for family in ("svc", "lr"):
                        configs.append(
                            dict(
                                stage="tf",
                                prep=prep,
                                features=features,
                                classifier=family,
                                param=DEFAULT_PARAM[family],
                                class_weight=NO_WEIGHT,
                                tf=tf,
                        )
                    )
    return configs


def stage_c_configs(prep):
    """The number treatment that won in A, stacked with each stemmer. When A chose no
    number treatment the stemmers have already run on their own, so there is nothing to stack."""
    if prep == "clean":
        return []
    return [
        dict(
            stage="C",
            prep=f"{prep}_{stemmer}",
            features=features,
            classifier=family,
            param=param,
            class_weight=weight,
            tf=tf,
        )
        for stemmer in STEMMERS
        for features in FEATURES
        for family, param, weight, tf in COMBO_CLASSIFIERS
    ]


def run_parallel(configs, data, replay, jobs):
    with parallel_config(backend="loky", n_jobs=jobs):
        return Parallel(verbose=5)(
            delayed(evaluate_config)(config, data, replay) for config in configs
        )


def pick_number_handling(frame):
    """The number handling with the highest CV Score averaged over all feature arms."""
    means = frame[frame["prep"].isin(NUMBER_HANDLING)].groupby("prep")["f1_mean"].mean()
    return means.idxmax(), means


def record_environment(args, data, jobs):
    versions = {
        name: metadata.version(name)
        for name in ("scikit-learn", "numpy", "scipy", "pandas", "jieba", "openpyxl", "nltk", "joblib")
    }
    info = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "jobs": jobs,
        "blas_threads_per_process": 1,
        "versions": versions,
        "data_file": os.path.abspath(args.data),
        "rows": len(data),
        "positive_rows": int((data.labels == 1).sum()),
        "rows_with_chinese": int(data.has_chinese.sum()),
        "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "replay": {"size": REPLAY_SIZE, "seed": REPLAY_SEED},
    }
    with open(os.path.join(args.out, "environment.json"), "w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2, ensure_ascii=False)
    # The Replay Set, pinned so a later harness replays the same rows.
    with open(os.path.join(args.out, "replay_indices.json"), "w", encoding="utf-8") as handle:
        json.dump(replay_indices(len(data)).tolist(), handle)


def run_grid(args, data, replay, jobs):
    configs = stage_a_configs()
    if args.smoke:
        configs = configs[::37]
    print(f"stage A: {len(configs)} configurations", flush=True)
    frame_a = pd.DataFrame(run_parallel(configs, data, replay, jobs))
    prep, means = pick_number_handling(frame_a)
    print("number handling, CV Score averaged over feature arms:")
    print((100 * means).round(3).to_string(), flush=True)
    print(f"stage B and tf run at preprocessing '{prep}'", flush=True)

    configs = stage_b_configs(prep) + stage_c_configs(prep)
    if args.smoke:
        configs = configs[::97]
    print(f"stage B, tf and C: {len(configs)} configurations", flush=True)
    frame_b = pd.DataFrame(run_parallel(configs, data, replay, jobs))

    frame = pd.concat([frame_a, frame_b], ignore_index=True)
    frame.insert(0, "description", [describe(as_config(row)) for row in frame.to_dict("records")])
    frame.to_csv(os.path.join(args.out, "grid.csv"), index=False)
    print(f"wrote {os.path.join(args.out, 'grid.csv')}: {len(frame)} configurations", flush=True)


def finalist_cv(config, data):
    """Everything that is cross-validation, for one finalist. Runs inside a worker."""
    build = lambda: build_pipeline(config)  # noqa: E731
    seeds, scored = {}, None
    for seed in SEEDS:
        cv = cross_validate(build, data, seed=seed, keep_scores=seed == 42)
        seeds[str(seed)] = summarize_cv(cv)
        if seed == 42:
            scored = cv
    thresholds = threshold_analysis(
        scored["scores"], data.labels, scored["fold_of"], score_kind(config)
    )
    controls = {}
    for rule in DEDUP_RULES:
        controls[f"training folds: {rule}"] = float(
            np.mean(cross_validate(build, data, train_rule=rule)["f1"])
        )
    controls["folds split by text"] = float(np.mean(cross_validate(build, data, by_text=True)["f1"]))
    controls["Chinese rows only"] = float(
        np.mean(cross_validate(build, data, rows=np.flatnonzero(data.has_chinese))["f1"])
    )
    controls["English rows only"] = float(
        np.mean(cross_validate(build, data, rows=np.flatnonzero(~data.has_chinese))["f1"])
    )
    return seeds, thresholds, controls


def calibrated_cost(config, data, replay):
    """What a Platt-scaled probability adds on top of a plain LinearSVC.

    CalibratedClassifierCV keeps one fitted copy of the whole pipeline per CV fold and
    transforms the text once per copy, which is where its cost comes from.
    """
    calibrated = CalibratedClassifierCV(build_pipeline(config), method="sigmoid", cv=FOLDS)
    started = time.perf_counter()
    calibrated.fit(data.texts, data.labels)
    fit_seconds = time.perf_counter() - started
    per_row, totals, cpu_totals = time_predictions(calibrated.predict_proba, replay)
    labels = calibrated.predict(data.texts)
    probability = calibrated.predict_proba(data.texts)
    from_probability = calibrated.classes_[probability.argmax(axis=1)]
    return {
        **{f"calibrated_{key}": value for key, value in latency_summary(per_row, totals, cpu_totals).items()},
        "calibrated_fit_seconds": fit_seconds,
        "calibrated_artifact_bytes": len(pickle.dumps(calibrated)),
        # predict votes among the fold models while predict_proba averages them, so the
        # label and the probability can disagree.
        "calibrated_label_disagreements": int((labels != from_probability).sum()),
    }


def memory_probe(artifact_path):
    command = [sys.executable, "-I", "-X", "utf8", os.path.join(HERE, "memory_probe.py"), artifact_path]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(result.stdout.strip().splitlines()[-1])


def machine_load():
    """Overall CPU load in percent, or None where it cannot be read."""
    try:
        if sys.platform == "win32":
            command = [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor).LoadPercentage",
            ]
            output = subprocess.run(command, capture_output=True, text=True, timeout=30).stdout
            output = output.lstrip("\ufeff").strip()
            return float(output) if output else None
        return min(100.0, 100 * os.getloadavg()[0] / (os.cpu_count() or 1))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def wait_for_quiet(limit, minutes):
    """Latency is only worth recording on an idle machine; give it time to become one."""
    deadline = time.monotonic() + 60 * minutes
    while True:
        load = machine_load()
        if load is None or load <= limit or time.monotonic() > deadline:
            return load
        print(f"CPU load {load:.0f}%, waiting for it to drop to {limit:.0f}%", flush=True)
        time.sleep(30)


def finalist_serve(config, data, replay, artifact_path=None):
    """Full-data fit, clean latency and Artifact size. Runs alone on the machine."""
    with threadpool_limits(1):
        pipeline = build_pipeline(config)
        started = time.perf_counter()
        pipeline.fit(data.texts, data.labels)
        fit_seconds = time.perf_counter() - started
        n_features = count_features(pipeline)
        blob = pickle.dumps(pipeline)
        if artifact_path:
            with open(artifact_path, "wb") as handle:
                handle.write(blob)
        per_row, totals, cpu_totals = time_predictions(pipeline.predict, replay, passes=5)
        serve = pipeline.predict_proba if hasattr(pipeline, "predict_proba") else pipeline.decision_function
        serve_row, serve_totals, serve_cpu = time_predictions(serve, replay, passes=5)
        calibrated = (
            calibrated_cost(config, data, replay) if config["classifier"] == "svc" else {}
        )
    memory = memory_probe(artifact_path) if artifact_path else {}
    return {
        "fit_seconds": fit_seconds,
        "n_features": n_features,
        "artifact_bytes": len(blob),
        **latency_summary(per_row, totals, cpu_totals),
        **{f"serve_{key}": value for key, value in latency_summary(serve_row, serve_totals, serve_cpu).items()},
        **calibrated,
        **memory,
        "load_percent": machine_load(),
    }


def pick_finalists(frame):
    """Three groups, with a configuration never appearing twice.

    lane  the anchor and the best of each structural lane: CV controls, more seeds, clean
          latency, memory
    arm   the best configuration of each feature arm: clean latency
    top   the best eight by grid CV Score: more seeds
    """
    is_anchor = (
        (frame["stage"] == "A")
        & (frame["prep"] == "raw")
        & (frame["features"] == "w1")
        & (frame["classifier"] == "svc")
    )
    picks, chosen = [], set()

    def add(lane, row, kind):
        if row["description"] not in chosen:
            chosen.add(row["description"])
            picks.append((lane, row, kind))

    add("anchor baseline", frame[is_anchor].iloc[0], LANE)
    for lane, select in LANES:
        best = frame[select(frame)].sort_values("f1_mean", ascending=False).iloc[0]
        add(lane, best, LANE)
    for features in FEATURES:
        group = frame[frame["features"] == features]
        if not group.empty:
            label = FEATURES[features]["label"]
            add(f"best of arm: {label}", group.sort_values("f1_mean", ascending=False).iloc[0], ARM)
    # Stage A and stage B both contain the anchor classifier on the winning preprocessing.
    ranked = frame.drop_duplicates("description").sort_values("f1_mean", ascending=False)
    for rank, (_, row) in enumerate(ranked.head(TOP_COUNT).iterrows(), start=1):
        add(f"seed-42 number {rank}", row, TOP)
    return picks


def run_finalists(args, data, replay, jobs):
    frame = pd.read_csv(os.path.join(args.out, "grid.csv"))
    picks = pick_finalists(frame)
    configs = [as_config(row) for _, row, _ in picks]
    cv_positions = [i for i, (_, _, kind) in enumerate(picks) if kind in (LANE, TOP)]
    print(f"finalists: cross-validation for {len(cv_positions)} configurations, in parallel", flush=True)
    cv_parts = dict(
        zip(
            cv_positions,
            run_parallel_finalist([configs[i] for i in cv_positions], data, jobs),
        )
    )

    load = wait_for_quiet(args.max_load, args.wait_minutes)
    print(f"measuring latency at {load:.0f}% CPU load", flush=True)

    artifacts = os.path.join(args.out, "artifacts")
    os.makedirs(artifacts, exist_ok=True)
    headlines, seed_rows, control_rows = [], [], []
    for index, ((lane, row, kind), config) in enumerate(zip(picks, configs)):
        if kind != TOP:
            print(f"{index + 1}/{len(picks)}: {row['description']}", flush=True)
        headline = {
            "lane": lane,
            "description": row["description"],
            **config,
            "score_kind": score_kind(config),
            "f1_mean": row["f1_mean"],
            "f1_std": row["f1_std"],
            "train_f1": row["train_f1"],
            "f1_chinese": row["f1_chinese"],
            "f1_english": row["f1_english"],
        }
        if kind != TOP:
            artifact_path = os.path.join(artifacts, f"{index}.pkl") if kind == LANE else None
            headline.update(finalist_serve(config, data, replay, artifact_path))
        if index in cv_parts:
            seeds, thresholds, controls = cv_parts[index]
            # The same seed and protocol as the grid: a mismatch would mean state leaked
            # between runs.
            if abs(seeds["42"]["f1_mean"] - row["f1_mean"]) > 1e-6:
                raise RuntimeError(
                    f"{row['description']}: grid {row['f1_mean']} vs rerun {seeds['42']['f1_mean']}"
                )
            seed_means = [entry["f1_mean"] for entry in seeds.values()]
            headline.update(
                f1_seeds_mean=float(np.mean(seed_means)),
                f1_seeds_std=float(np.std(seed_means)),
                within_chinese_f1=controls["Chinese rows only"],
                within_english_f1=controls["English rows only"],
                **thresholds,
            )
            for seed, entry in seeds.items():
                seed_rows.append({"lane": lane, "description": row["description"], "seed": int(seed), **entry})
            for label, value in controls.items():
                control_rows.append({"lane": lane, "description": row["description"], "control": label, "f1_mean": value})
        headlines.append(headline)

    pd.DataFrame(headlines).to_csv(os.path.join(args.out, "finalists.csv"), index=False)
    pd.DataFrame(seed_rows).to_csv(os.path.join(args.out, "finalist_seeds.csv"), index=False)
    pd.DataFrame(control_rows).to_csv(os.path.join(args.out, "finalist_controls.csv"), index=False)
    print(f"wrote finalists.csv, finalist_seeds.csv, finalist_controls.csv in {args.out}", flush=True)


def run_parallel_finalist(configs, data, jobs):
    with parallel_config(backend="loky", n_jobs=jobs):
        return Parallel(verbose=1)(delayed(finalist_cv)(config, data) for config in configs)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", required=True, help="training_news-sentiment.xlsx")
    parser.add_argument("--out", default=os.path.join(HERE, "results"))
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument("--nltk-data", default=os.path.join(HERE, ".nltk_data"))
    parser.add_argument(
        "--only", choices=("grid", "finalists"), help="run one stage; finalists reads grid.csv"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="a thin slice of the grid, to check the plumbing"
    )
    parser.add_argument(
        "--max-load",
        type=float,
        default=25.0,
        help="start the clean latency pass once CPU load is at or below this percent",
    )
    parser.add_argument(
        "--wait-minutes",
        type=float,
        default=60.0,
        help="how long to wait for --max-load before measuring anyway",
    )
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    text.ensure_wordnet(args.nltk_data)
    text.warm_jieba()
    data = load_data(args.data)
    replay = data.texts[replay_indices(len(data))]
    record_environment(args, data, args.jobs)
    print(f"{len(data)} rows, replaying {len(replay)}", flush=True)

    if args.only != "finalists":
        run_grid(args, data, replay, args.jobs)
        if args.smoke:
            return
    run_finalists(args, data, replay, args.jobs)
    write_tables(args.out)
    print(f"wrote {os.path.join(args.out, 'tables.md')}", flush=True)


if __name__ == "__main__":
    main()
