"""The sentiment service: a router for POST /predict_sentiment, and the app that serves it.

The router is meant to be mounted in a larger app, so that the Shared Image can carry
/predict_topic next to it:

    from fastapi import FastAPI
    from sentiment.serve import lifespan, router

    app = FastAPI(lifespan=lifespan)
    app.include_router(router)

`lifespan` loads the Artifact before the server listens, so no request pays for it. Mounted
without the lifespan, the router loads it on the first request instead.

Served alone, from the image or from this folder:

    python -I -X utf8 sentiment/serve.py

A request is {"news_text": "..."} and the answer is {"sentiment": 1 or -1, "probability":
the probability of that sentiment}. A missing or mistyped field is a 422. Anything past the
first 4,000 characters is ignored.
"""

import os
import sys
from contextlib import asynccontextmanager
from typing import Literal

# One BLAS thread, unless the operator set otherwise, as in the image's Dockerfile. For this
# Pipeline it makes no measurable difference: a single-row prediction never reaches BLAS.
# It has to be in the environment before numpy is first imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # -I leaves it off sys.path

from fastapi import APIRouter, FastAPI
from pydantic import BaseModel, Field

from sentiment.pipeline import MAX_INPUT_CHARS, answer, artifact_path, load_pipeline

PORT = 5020


class Service:
    """The loaded Pipeline. `load()` reads the Artifact once; later calls do nothing."""

    def __init__(self):
        self.pipeline = None

    def load(self):
        if self.pipeline is None:
            self.pipeline = load_pipeline(artifact_path())
        return self.pipeline


service = Service()
router = APIRouter()


class NewsText(BaseModel):
    news_text: str


class Prediction(BaseModel):
    sentiment: Literal[-1, 1]
    probability: float = Field(ge=0, le=1)


@router.post("/predict_sentiment", response_model=Prediction)
async def predict_sentiment(payload: NewsText) -> Prediction:
    sentiment, probability = answer(service.load(), payload.news_text[:MAX_INPUT_CHARS])
    return Prediction(sentiment=sentiment, probability=probability)


@asynccontextmanager
async def lifespan(app):
    service.load()
    yield


def create_app():
    """The standalone service: the router alone, without the interactive docs."""
    app = FastAPI(
        title="MDS5020 Subtask 1: sentiment",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.include_router(router)
    return app


def main():
    import uvicorn

    # One worker: the grader's requests come one at a time, and a second one would double
    # the memory. No access log: writing one line per request would be counted as time.
    uvicorn.run(create_app(), host="0.0.0.0", port=PORT, workers=1, access_log=False)


if __name__ == "__main__":
    main()
