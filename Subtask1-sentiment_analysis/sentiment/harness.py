"""A local stand-in for the evaluation harness, with the tools around it.

The course's harness sends one POST request per news item, in sequence, and measures the wall
time across all of them, leaving container startup out. `bench` does the same against a
running service, so the Sentiment Image can be checked before it is submitted:

    python -I -X utf8 sentiment/harness.py bench --url http://127.0.0.1:5020 \
        --replay tests/replay_set.json --out bench.json

It needs only the standard library, so it runs wherever it is convenient: inside the
container with `docker exec`, which is how to time one started with --network none, or on
the host against a published port. verify.sh runs all of it and keeps the records.

  replay   write the Replay Set, 2,000 training rows in row order (needs pandas, openpyxl)
  bench    time a set of texts going through the API, checking every answer on the way
  memory   what the container's cgroup and the service process are using
  compare  do two Artifacts answer a set of texts alike?
"""

import argparse
import hashlib
import http.client
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # -I leaves it off sys.path

PATH = "/predict_sentiment"
HEADERS = {"Content-Type": "application/json; charset=utf-8"}
CONNECTIONS = ("keep-alive", "fresh")


class ContractError(RuntimeError):
    """A response that breaks the API contract."""


def read_texts(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def checked_answer(status, content_type, raw):
    """The (sentiment, probability) in a response, or an error saying how it breaks the
    contract: status 200, JSON in UTF-8, exactly the two fields, each of its type."""
    answer = None
    if status != 200:
        problem = f"status {status}"
    elif not content_type or content_type.split(";")[0].strip() != "application/json":
        problem = f"Content-Type {content_type!r}"
    else:
        try:
            answer = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            problem = f"body is not JSON in UTF-8: {error}"
        else:
            problem = check_fields(answer)
    if problem:
        raise ContractError(f"{problem}: {raw[:200]!r}")
    return answer["sentiment"], answer["probability"]


def check_fields(answer):
    """None when the decoded body is a valid answer, else what is wrong with it."""
    if not isinstance(answer, dict) or set(answer) != {"sentiment", "probability"}:
        return f"keys {sorted(answer) if isinstance(answer, dict) else type(answer).__name__}"
    sentiment, probability = answer["sentiment"], answer["probability"]
    if type(sentiment) is not int or sentiment not in (-1, 1):
        return f"sentiment {sentiment!r}"
    if type(probability) not in (int, float) or not 0 <= probability <= 1:
        return f"probability {probability!r}"
    return None


def send(connection, text):
    """One request: status, Content-Type, body, and the seconds until the body was read."""
    body = json.dumps({"news_text": text}, ensure_ascii=False).encode("utf-8")
    started = time.perf_counter()
    connection.request("POST", PATH, body=body, headers=HEADERS)
    response = connection.getresponse()
    raw = response.read()
    return response.status, response.getheader("Content-Type"), raw, time.perf_counter() - started


def replay_pass(url, texts, connection_mode):
    """One pass over the texts, in order: the seconds each request took, the answers that
    came back, and the wall time of the whole pass. `fresh` opens a connection per request,
    the way a client without a session does; `keep-alive` reuses one."""
    host, port = urlsplit(url).hostname, urlsplit(url).port or 80
    seconds, answers = [], []
    connection = None
    started = time.perf_counter()
    for text in texts:
        if connection_mode == "fresh" or connection is None:
            connection = http.client.HTTPConnection(host, port, timeout=30)
        status, content_type, raw, elapsed = send(connection, text)
        seconds.append(elapsed)
        answers.append(checked_answer(status, content_type, raw))
        if connection_mode == "fresh":
            connection.close()
    if connection is not None:
        connection.close()
    return {"wall_seconds": time.perf_counter() - started, "seconds": seconds, "answers": answers}


def summarize(seconds):
    """Percentiles by nearest rank, so they are never interpolated below a real request."""
    ordered = sorted(seconds)

    def at(percent):
        return 1000 * ordered[max(0, math.ceil(percent / 100 * len(ordered)) - 1)]

    return {
        "rows": len(ordered),
        "p50_ms": at(50),
        "p90_ms": at(90),
        "p99_ms": at(99),
        "max_ms": 1000 * ordered[-1],
        "mean_ms": 1000 * sum(ordered) / len(ordered),
    }


def difference(left, right):
    """How two sequences of (sentiment, probability) answers differ."""
    pairs = list(zip(list(left), list(right)))
    return {
        "rows_with_a_different_sentiment": sum(int(a[0]) != int(b[0]) for a, b in pairs),
        "largest_probability_difference": max(abs(a[1] - float(b[1])) for a, b in pairs),
    }


def in_process_difference(texts, answers):
    """The API's answers against the Pipeline's own, loaded from the Artifact."""
    from sentiment.pipeline import answer_many, load_pipeline

    sentiments, probabilities = answer_many(load_pipeline(), texts)
    return difference(answers, zip(sentiments.tolist(), probabilities.tolist()))


def write_or_print(result, out):
    if out:
        with open(out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
    else:
        json.dump(result, sys.stdout, indent=2, ensure_ascii=False)
        print()


def replay(args):
    """The Replay Set: the rows an index file names, their News Texts in row order."""
    import pandas as pd

    frame = pd.read_excel(args.data, usecols=["news_title"])
    indices = json.loads(Path(args.indices).read_text())
    texts = [str(frame["news_title"].iloc[index]) for index in indices]
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(texts, handle, ensure_ascii=False)
    print(f"wrote {len(texts)} News Texts to {args.out}", file=sys.stderr)


def bench(args):
    texts = read_texts(args.replay)[: args.limit]
    passes = [replay_pass(args.url, texts, args.connection) for _ in range(args.passes)]
    best = min(passes, key=lambda one: one["wall_seconds"])
    result = {
        "url": args.url,
        "connection": args.connection,
        "rows": len(texts),
        "passes": len(passes),
        "first_request_ms": 1000 * passes[0]["seconds"][0],
        "pass_wall_ms": [1000 * one["wall_seconds"] for one in passes],
        "best_pass": summarize(best["seconds"]),
        "sentiment_counts": {str(sentiment): sum(1 for a in best["answers"] if a[0] == sentiment) for sentiment in (-1, 1)},
        "probability_min": min(a[1] for a in best["answers"]),
        "probability_max": max(a[1] for a in best["answers"]),
    }
    if args.compare_in_process:
        result["in_process"] = in_process_difference(texts, best["answers"])
    print(
        f"{len(texts)} rows over {args.connection} to {args.url}: first request "
        f"{result['first_request_ms']:.2f} ms, best pass {result['best_pass']['rows']} rows in "
        f"{min(result['pass_wall_ms']) / 1000:.2f} s, p50 {result['best_pass']['p50_ms']:.2f} ms, "
        f"p99 {result['best_pass']['p99_ms']:.2f} ms, max {result['best_pass']['max_ms']:.2f} ms"
        + (f"; in-process difference {result['in_process']}" if args.compare_in_process else ""),
        file=sys.stderr,
    )
    write_or_print(result, args.out)


def memory(args):
    """The cgroup's usage and peak next to the service process's resident set."""
    cgroup = Path("/sys/fs/cgroup")

    def counter(name):
        try:
            return (cgroup / name).read_text().split()[0]
        except OSError:
            return None

    stat = {}
    try:
        for line in (cgroup / "memory.stat").read_text().splitlines():
            name, value = line.split()
            if name in ("anon", "file", "kernel", "shmem", "slab"):
                stat[f"{name}_bytes"] = int(value)
    except OSError:
        pass
    process = {}
    try:
        for line in Path(f"/proc/{args.pid}/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                name, value, _ = line.split()
                process[name.rstrip(":").lower() + "_bytes"] = 1024 * int(value)
    except OSError:
        pass
    limit = counter("memory.max")
    current, peak = counter("memory.current"), counter("memory.peak")
    result = {
        "limit_bytes": None if limit in (None, "max") else int(limit),
        "current_bytes": None if current is None else int(current),
        "peak_bytes": None if peak is None else int(peak),
        "stat_bytes": stat,
        "process": process,
    }
    mib = 1024 * 1024
    summary = ", ".join(
        f"{name} {value / mib:.0f} MiB"
        for name, value in (
            ("cgroup current", result["current_bytes"]),
            ("peak", result["peak_bytes"]),
            ("anon", stat.get("anon_bytes")),
            ("file cache", stat.get("file_bytes")),
            ("process RSS", process.get("vmrss_bytes")),
            ("process peak RSS", process.get("vmhwm_bytes")),
        )
        if value is not None
    )
    print(f"memory: {summary}", file=sys.stderr)
    write_or_print(result, args.out)


def compare(args):
    """Two Artifacts: are they the same bytes, and do they answer the texts alike?"""
    from sentiment.pipeline import answer_many

    texts = read_texts(args.texts)
    result = {"texts": len(texts), "artifacts": {}}
    answers = []
    for name, path in (("a", args.a), ("b", args.b)):
        with open(path, "rb") as handle:
            sentiments, probabilities = answer_many(pickle.load(handle), texts)
        answers.append(zip(sentiments.tolist(), probabilities.tolist()))
        result["artifacts"][name] = {
            "file": path,
            "bytes": os.path.getsize(path),
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        }
    digests = [entry["sha256"] for entry in result["artifacts"].values()]
    result["identical_bytes"] = len(set(digests)) == 1
    result.update(difference(*answers))
    print(
        f"{len(texts)} texts: identical bytes {result['identical_bytes']}, "
        f"{result['rows_with_a_different_sentiment']} rows with a different sentiment, "
        f"largest probability difference {result['largest_probability_difference']:.3g}",
        file=sys.stderr,
    )
    write_or_print(result, args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    make = commands.add_parser("replay", help="write the Replay Set")
    make.add_argument("--data", required=True, help="training_news-sentiment.xlsx")
    make.add_argument("--indices", required=True, help="row numbers, as experiments/results/replay_indices.json")
    make.add_argument("--out", required=True)
    make.set_defaults(run=replay)

    time_it = commands.add_parser("bench", help="time the Replay Set through the API")
    time_it.add_argument("--url", default="http://127.0.0.1:5020")
    time_it.add_argument("--replay", required=True, help="texts, as written by replay")
    time_it.add_argument("--connection", choices=CONNECTIONS, default="keep-alive")
    time_it.add_argument("--passes", type=int, default=1)
    time_it.add_argument("--limit", type=int, default=None, help="only the first N texts")
    time_it.add_argument("--compare-in-process", action="store_true", help="also check the answers against the Artifact's")
    time_it.add_argument("--out", help="write JSON here; stdout when omitted")
    time_it.set_defaults(run=bench)

    measure = commands.add_parser("memory", help="read the cgroup's memory; run inside the container")
    measure.add_argument("--pid", type=int, default=1, help="the service process")
    measure.add_argument("--out")
    measure.set_defaults(run=memory)

    pair = commands.add_parser("compare", help="compare two Artifacts")
    pair.add_argument("--a", required=True)
    pair.add_argument("--b", required=True)
    pair.add_argument("--texts", required=True, help="texts to answer, as written by replay")
    pair.add_argument("--out")
    pair.set_defaults(run=compare)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
