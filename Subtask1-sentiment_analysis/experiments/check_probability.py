"""What giving LinearSVC a probability costs, and what it does to the CV Score, for the
configurations the locked Pipeline was chosen from. Writes results/probability_check.json.

The bakeoff timed CalibratedClassifierCV in its default mode, which keeps one fitted
pipeline per CV fold. This script times the other ways to answer a request too, and
cross-validates each configuration as deployed, the calibrated object itself, over the
bakeoff's five CV seeds next to the bare LinearSVC on the same folds. It ends with two
training runs in fresh interpreters, to see that they answer the Replay Set alike.

    python -I -X utf8 experiments/check_probability.py --data training_news-sentiment.xlsx --out experiments/results
"""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import pickle
import platform
import subprocess
import sys
from datetime import datetime

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves it off sys.path

import numpy as np
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from bakeoff import text
from bakeoff.calibration import SEED, answers, build_calibrated, calibrated_cv
from bakeoff.evaluate import FOLDS, latency_summary, load_data, replay_indices, time_predictions
from bakeoff.space import build_pipeline, describe
from run_bakeoff import SEEDS, machine_load, memory_probe, wait_for_quiet

HERE = os.path.dirname(os.path.abspath(__file__))
# The locked Pipeline first, then what it was chosen from. Latency is timed for the two
# feature arms only: class weighting and stemming barely move it.
CONFIGS = {
    "word and character features": dict(
        prep="drop_porter",
        features="u12jr+c25",
        classifier="svc",
        param=1,
        class_weight="none",
        tf="default",
    ),
    "word features only": dict(
        prep="drop_porter",
        features="w2jr",
        classifier="svc",
        param=1,
        class_weight="none",
        tf="default",
    ),
    "word and character features, no stemming": dict(
        prep="drop",
        features="u12jr+c25",
        classifier="svc",
        param=1,
        class_weight="none",
        tf="default",
    ),
    "word and character features, class weighting": dict(
        prep="drop_porter",
        features="u12jr+c25",
        classifier="svc",
        param=1,
        class_weight="balanced",
        tf="default",
    ),
    "word features only, class weighting": dict(
        prep="drop_porter",
        features="w2jr",
        classifier="svc",
        param=1,
        class_weight="balanced",
        tf="default",
    ),
}
LOCKED = "word and character features"
TIMED = (LOCKED, "word features only")
WAYS = (
    ("label from LinearSVC", None),
    ("one copy, probability", False),
    ("one copy per fold, probability", True),
)


def answer_costs(config, data, replay):
    """What one request costs under each way of answering it."""
    plain = build_pipeline(config)
    plain.fit(data.texts, data.labels)
    objects = {"label from LinearSVC": (plain, plain.predict)}
    for name, ensemble in WAYS[1:]:
        calibrated = build_calibrated(config, ensemble)
        calibrated.fit(data.texts, data.labels)
        objects[name] = (calibrated, calibrated.predict_proba)
    out = {}
    for name, (fitted, answer) in objects.items():
        per_row, totals, cpu_totals = time_predictions(answer, replay, passes=5)
        out[name] = {
            **latency_summary(per_row, totals, cpu_totals),
            "artifact_bytes": len(pickle.dumps(fitted)),
        }
    for name, _ in WAYS[1:]:
        out[name]["fitted_pipelines"] = len(objects[name][0].calibrated_classifiers_)
    return out


def paired_against_locked(results):
    """How each other configuration scores against the locked one as deployed: the mean
    and spread of the per-seed difference, and how many seeds it won."""
    locked = results[LOCKED]["cv"]["seeds"]
    out = {}
    for name, result in results.items():
        if name == LOCKED:
            continue
        difference = np.array(
            [
                seed_out["f1_mean"] - locked[number]["f1_mean"]
                for number, seed_out in result["cv"]["seeds"].items()
            ]
        )
        out[name] = {
            "difference_mean": float(difference.mean()),
            "difference_std": float(difference.std()),
            "seeds_won": int((difference > 0).sum()),
            "seeds": len(difference),
        }
    return out


def fingerprint(args):
    """A fresh interpreter's training run: how it answers the Replay Set, and a digest of
    the Artifact it produced, which is left in --out for memory_probe.py."""
    data = load_data(args.data)
    calibrated = build_calibrated(CONFIGS[LOCKED])
    calibrated.fit(data.texts, data.labels)
    labels, positive = answers(calibrated, data.texts[replay_indices(len(data))])
    blob = pickle.dumps(calibrated)
    artifact = os.path.join(args.out, "artifacts", "calibrated.pkl")
    os.makedirs(os.path.dirname(artifact), exist_ok=True)
    with open(artifact, "wb") as handle:
        handle.write(blob)
    print(
        json.dumps(
            {
                "labels": [int(label) for label in labels],
                "positive_probability": [float(value) for value in positive],
                "artifact_sha256": hashlib.sha256(blob).hexdigest(),
            }
        )
    )


def retrain_check(args):
    """Two training runs, each in a fresh interpreter: do they answer the same way?"""
    runs = []
    for _ in range(2):
        command = [
            sys.executable, "-I", "-X", "utf8", os.path.abspath(__file__),
            "--data", args.data, "--out", args.out, "--fingerprint",
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", check=True
        )
        runs.append(json.loads(result.stdout.strip().splitlines()[-1]))
    first, second = runs
    return {
        "replay_rows": len(first["labels"]),
        "rows_with_a_different_label": sum(a != b for a, b in zip(first["labels"], second["labels"])),
        "largest_probability_difference": max(
            abs(a - b)
            for a, b in zip(first["positive_probability"], second["positive_probability"])
        ),
        "identical_artifacts": first["artifact_sha256"] == second["artifact_sha256"],
        "fresh_interpreter": memory_probe(
            os.path.join(args.out, "artifacts", "calibrated.pkl")
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", required=True, help="training_news-sentiment.xlsx")
    parser.add_argument("--out", default=os.path.join(HERE, "results"))
    parser.add_argument(
        "--jobs", type=int, default=min(len(CONFIGS), max(1, (os.cpu_count() or 2) - 4))
    )
    parser.add_argument(
        "--max-load",
        type=float,
        default=25.0,
        help="start the latency pass once CPU load is at or below this percent",
    )
    parser.add_argument(
        "--wait-minutes",
        type=float,
        default=10.0,
        help="how long to wait for --max-load before measuring anyway",
    )
    parser.add_argument("--fingerprint", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fingerprint:
        fingerprint(args)
        return

    os.makedirs(args.out, exist_ok=True)
    text.warm_jieba()
    with threadpool_limits(1):
        data = load_data(args.data)
        replay = data.texts[replay_indices(len(data))]
        results = {name: {"configuration": describe(config)} for name, config in CONFIGS.items()}
        # Latency needs the machine to itself; the CV runs do not, so they come after it.
        load_before = wait_for_quiet(args.max_load, args.wait_minutes)
        for name in TIMED:
            print(f"{name}: {results[name]['configuration']}", flush=True)
            results[name]["answer_costs"] = answer_costs(CONFIGS[name], data, replay)
        with parallel_config(backend="loky", n_jobs=args.jobs):
            cvs = Parallel(verbose=1)(
                delayed(calibrated_cv)(config, data, SEEDS) for config in CONFIGS.values()
            )
        for result, cv in zip(results.values(), cvs):
            result["cv"] = cv
        retrained = retrain_check(args)
        info = {
            "run_at": datetime.now().isoformat(timespec="seconds"),
            "python": sys.version,
            "platform": platform.platform(),
            "versions": {
                name: metadata.version(name)
                for name in ("scikit-learn", "numpy", "scipy", "pandas", "jieba", "nltk")
            },
            "data_file": os.path.abspath(args.data),
            "rows": len(data),
            "locked": LOCKED,
            "calibration": "CalibratedClassifierCV(method='sigmoid', ensemble=False)",
            "inner_cv": f"StratifiedKFold(n_splits={FOLDS}, shuffle=True, random_state={SEED})",
            "load_percent": {"before_latency": load_before, "after_latency": machine_load()},
            "configurations": results,
            "paired_against_locked": paired_against_locked(results),
            "retraining": retrained,
        }
    with open(os.path.join(args.out, "probability_check.json"), "w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2, ensure_ascii=False)

    for name, result in results.items():
        print(f"\n{name}: {result['configuration']}")
        for way, cost in result.get("answer_costs", {}).items():
            print(
                f"  {way}: p99 {cost['p99_ms']:.2f} ms, {cost['cpu_ms_per_row']:.3f} ms CPU per row"
            )
        over = result["cv"]["over_seeds"]
        print(
            f"  CV Score over {len(result['cv']['seeds'])} seeds: as deployed "
            f"{100 * over['f1_mean']:.2f} +/- {100 * over['f1_std']:.2f}, bare LinearSVC "
            f"{100 * over['f1_plain_mean']:.2f} +/- {100 * over['f1_plain_std']:.2f}"
        )
    print(f"\npaired against '{LOCKED}' as deployed:")
    for name, paired in info["paired_against_locked"].items():
        print(
            f"  {name}: {100 * paired['difference_mean']:+.2f} +/- "
            f"{100 * paired['difference_std']:.2f}, won {paired['seeds_won']} of {paired['seeds']}"
        )
    print(
        f"\nretraining: {retrained['rows_with_a_different_label']} of "
        f"{retrained['replay_rows']} labels differ, largest probability difference "
        f"{retrained['largest_probability_difference']:.3g}, identical Artifacts: "
        f"{retrained['identical_artifacts']}"
    )
    print(f"wrote {os.path.join(args.out, 'probability_check.json')}", flush=True)


if __name__ == "__main__":
    main()
