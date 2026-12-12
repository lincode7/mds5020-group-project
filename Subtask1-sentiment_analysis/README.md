# Sentiment Image

MDS5020 Subtask 1. A container image that serves one endpoint:

```
POST /predict_sentiment      {"news_text": "..."}   ->   {"sentiment": 1, "probability": 0.98}
```

`sentiment` is 1 or -1, `probability` is the probability of that sentiment, so it is never
below 0.5. A missing or mistyped `news_text`, or a body that is not a JSON object, is a 422.
An empty text is predicted like any other. Anything past the first 4,000 characters is
ignored. There is no other endpoint.

## Layout

| Path | What it is |
|---|---|
| `sentiment/text.py` | preprocessing: clean, drop numbers, Porter-stem, jieba-segment |
| `sentiment/pipeline.py` | the Pipeline: how it is built, loaded and asked for an answer |
| `sentiment/train.py` | the training entry: the CV Score, then the Artifact |
| `sentiment/serve.py` | the router for `/predict_sentiment`, and the service around it |
| `sentiment/harness.py` | a local stand-in for the evaluation harness |
| `tests/` | the contract tests, and `replay_set.json`, the Replay Set |
| `artifacts/` | `sentiment_pipeline.pkl`, the Artifact, and `cv_results.json` |
| `verification/` | the records `verify.sh` writes |
| `experiments/` | the bakeoff the configuration was chosen in; not part of the image |

## Build

```bash
docker build -t sentiment-image:dev .
```

The first build has no Artifact, because training happens in the image, on the locked
versions. Train, then build again; the second build only adds `artifacts/`:

```bash
docker run --rm -v "$PWD/training_news-sentiment.xlsx:/data/input.xlsx:ro" \
    -v "$PWD/artifacts:/out" sentiment-image:dev \
    python -I -X utf8 sentiment/train.py --data /data/input.xlsx --out /out
docker build -t sentiment-image:dev .
```

Training takes about half a minute and writes the Artifact and `cv_results.json`. pip
downloads from the Aliyun mirror at build time; to build elsewhere, pass
`--build-arg PIP_INDEX_URL=https://pypi.org/simple`.

Under Git Bash for Windows, run `export MSYS_NO_PATHCONV=1` first and write the host paths
the Windows way (`"D:/path/training_news-sentiment.xlsx:/data/input.xlsx:ro"`), otherwise
Git Bash rewrites the container paths.

## Run

```bash
docker run -d --name sentiment -p 5020:5020 --memory=900m sentiment-image:dev
curl -s -X POST http://localhost:5020/predict_sentiment \
    -H 'Content-Type: application/json' -d '{"news_text": "Profit rose 12% to EUR 5 mn"}'
```

The Artifact, NLTK and jieba's dictionary are all loaded before the server listens, so the
first request costs what the others do. The service needs no network: a container started
with `--network none` serves, and so does one with `--read-only` and no writable directory.

## Test and verify

```bash
# the contract, inside the container
docker exec sentiment python -I -X utf8 -m unittest discover -s tests -t /app -v

# the Replay Set through the API, 2,000 training rows, one request each in sequence
python -I -X utf8 sentiment/harness.py bench --url http://127.0.0.1:5020 --replay tests/replay_set.json
```

The tests need the package and the Artifact, so on the host they need the requirements
installed; there, `SENTIMENT_URL=http://127.0.0.1:5020 python -I -X utf8 -m unittest discover
-s tests -t . -v` runs them against a published port.

`verify.sh` runs all of it against an image and writes the records into `verification/`: the
tests, the Replay Set timed from inside a container started with `--memory=900m --network
none` (the closest stand-in for the grader's harness), the memory before and after, a
read-only root, the same from the host through a published port, and two retrainings against
each other and the shipped Artifact. It waits for the CPU to be idle before timing anything.

```bash
bash verify.sh sentiment-image:dev
```

`harness.py` needs only the standard library. `harness.py bench --connection fresh` opens a
connection per request instead of reusing one, `harness.py memory` reads the container's
memory from inside, and `harness.py compare --a x.pkl --b y.pkl --texts t.json` says whether
two Artifacts answer alike.

## Reproduce

To retrain is the command under *Build*. Inside the image it gives a file with the SHA-256
recorded in `artifacts/cv_results.json`:

```bash
sha256sum artifacts/sentiment_pipeline.pkl
```

Trained on another platform the file differs in its last bits: on a Windows host with Python
3.13.15 it had another SHA-256, and the answers differed by at most 2.2e-16.
To rebuild the Replay Set:

```bash
docker run --rm -v "$PWD/training_news-sentiment.xlsx:/data/input.xlsx:ro" \
    -v "$PWD/experiments/results:/results:ro" -v "$PWD/tests:/out" sentiment-image:dev \
    python -I -X utf8 sentiment/harness.py replay \
    --data /data/input.xlsx --indices /results/replay_indices.json --out /out/replay_set.json
```

## The Pipeline

Preprocessing is basic cleaning, dropping numbers, Porter stemming of the Latin-alphabet runs
and jieba segmentation of the rows that contain Chinese. The features are the union of word
1-2 grams over jieba's tokens and character 2-5 grams within words, as TF-IDF. A linear SVM
with C=1 sits on top. It has no probability, so a sigmoid is fitted on the scores of a
stratified 5-fold cross-validation; one Pipeline, fitted on all 6,466 rows, answers each
request, transforming the text once.

The CV Score, as the course defines it, is the mean of the fold-level weighted F1-score from
a stratified 5-fold cross-validation on the training data, each fold training the calibrated
Pipeline as deployed. It is **84.64** (0.8463558164093543), fold by fold in
`artifacts/cv_results.json`. Three things to know about that number:

- The configuration was chosen on the same folds it is scored with. Of the 779 compared,
  the best eight are within 84.31 to 84.65 when each is averaged over five CV seeds, so the
  choice between them was made on simplicity and cost. The selection bias this leaves in the
  reported score is about 0.3 at most.
- Over five CV seeds, the Pipeline as deployed scores 84.58 ± 0.36.
- Its weakest class is negative rows without Chinese: F1 0.73 to 0.75.

## Mounting the router in another app

The router is separate from the app around it, so the Shared Image can serve it next to
`/predict_topic`:

```python
from fastapi import FastAPI
from sentiment.serve import lifespan, router

app = FastAPI(lifespan=lifespan)
app.include_router(router)
```

Copy `sentiment/` and `artifacts/` side by side, as they are here: the router reads the
Artifact from `artifacts/` next to the package, unless `SENTIMENT_ARTIFACT` points elsewhere.
`lifespan` loads it before the server listens; without the lifespan the first request loads
it. Three things to carry over into the other image's Dockerfile:

- `ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`, before Python starts.
- The step that builds jieba's dictionary cache into `.cache` next to the package, with
  `chmod 644`. Without it the service still runs, but a container with a read-only root and
  no writable temporary directory cannot start.
- One uvicorn worker, with the access log off.

## Measured

From `verification/`, on a Windows host with Docker Desktop: the image is 797 MB uncompressed
(about 190 MB as pushed). Inside a container started with `--memory=900m --network none`:

| | keep-alive | a connection per request |
|---|---|---|
| Replay Set, 2,000 rows | 3.61 s | 3.79 s |
| p50 / p99 per request | 1.68 / 3.45 ms | 1.75 / 3.38 ms |
| first request | 4.69 ms | 4.22 ms |

`docker stats` shows 191 MiB before the Replay Set and 193 MiB after it; the Artifact is
2.78 MB. All 6,466 training rows take about 12 s. From the host through Docker Desktop's
published port the same 2,000 rows take 4.72 s on one connection and 24.96 s on a connection
per request; that cost is the port forwarding, not the service.
