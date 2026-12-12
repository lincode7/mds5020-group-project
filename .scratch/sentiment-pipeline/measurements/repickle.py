"""Throwaway: where do two Artifacts of separate training runs differ?"""
import pickle
import sys

import numpy as np

sys.path.insert(0, "/app")


def load(name):
    with open(name, "rb") as handle:
        return pickle.load(handle)


def walk(x, y, path="root"):
    if type(x) is not type(y):
        print("type differs at", path)
        return
    if isinstance(x, dict):
        if list(x) != list(y):
            shared = set(x) & set(y)
            if set(x) == set(y) and list(x) != list(y):
                print(f"dict key ORDER differs at {path} ({len(x)} keys)")
            else:
                print(f"dict keys differ at {path}: {len(set(x) ^ set(y))}")
        for key in x:
            if key in y:
                walk(x[key], y[key], f"{path}[{key!r}]")
    elif isinstance(x, (list, tuple)):
        if len(x) != len(y):
            print("length differs at", path)
        for index, (left, right) in enumerate(zip(x, y)):
            walk(left, right, f"{path}[{index}]")
    elif isinstance(x, (set, frozenset)):
        if set(x) != set(y):
            print(f"set contents differ at {path}: {len(set(x) ^ set(y))} elements")
        elif list(x) != list(y):
            print(f"set iteration order differs at {path} ({len(x)} elements)")
    elif isinstance(x, np.ndarray):
        if x.shape != y.shape or x.dtype != y.dtype:
            print("array shape or dtype differs at", path)
        elif not np.array_equal(x, y, equal_nan=True):
            print(f"array VALUES differ at {path}: {int((x != y).sum())} of {x.size}, largest {np.nanmax(np.abs(x - y)):.3g}")
    elif isinstance(x, float):
        if x != y:
            print(f"float differs at {path}: {x!r} vs {y!r}")
    elif hasattr(x, "__dict__") or hasattr(x, "__slots__"):
        left = {**getattr(x, "__dict__", {}), **{name: getattr(x, name) for name in getattr(x, "__slots__", ())}}
        right = {**getattr(y, "__dict__", {}), **{name: getattr(y, name) for name in getattr(y, "__slots__", ())}}
        walk(left, right, path)
    else:
        try:
            same = bool(x == y)
        except Exception:
            same = "cannot compare"
        if same is not True:
            print("value differs at", path, same)


a, b = load(sys.argv[1]), load(sys.argv[2])
print("bytes identical once both are in one process:", pickle.dumps(a) == pickle.dumps(b))
walk(a, b)
print("walk finished")
