"""Throwaway: the attribute tree of the shipped Artifact, stopping at leaves; sets and ids flagged."""
import pickle
import sys

sys.path.insert(0, "/app")

with open("/app/artifacts/sentiment_pipeline.pkl", "rb") as handle:
    model = pickle.load(handle)

def describe(value):
    if isinstance(value, (set, frozenset)):
        return f"SET of {len(value)}"
    if hasattr(value, "__dict__") and not isinstance(value, (list, tuple, dict)):
        return type(value).__name__
    if hasattr(value, "shape"):
        return f"array{getattr(value, 'shape', '')} {getattr(value, 'dtype', '')}"
    return f"{type(value).__name__} {str(value)[:40]!r}"

def tree(obj, path, depth, seen):
    if id(obj) in seen or depth > 14:
        return
    seen.add(id(obj))
    items = []
    if hasattr(obj, "__dict__"):
        items += list(vars(obj).items())
    if isinstance(obj, (list, tuple)) and len(obj) < 60:
        items += [(str(i), v) for i, v in enumerate(obj)]
    for name, value in items:
        here = f"{path}.{name}"
        if isinstance(value, (set, frozenset)) or name.endswith("_stop_words_id"):
            print(f"{here}: {describe(value)}")
        if False:
            print(f"{here}: {describe(value)}")
        tree(value, here, depth + 1, seen)

tree(model.calibrated_classifiers_, "fitted", 0, set())
