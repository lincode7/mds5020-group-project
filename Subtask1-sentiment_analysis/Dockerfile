# Sentiment Image of MDS5020 Subtask 1: the Pipeline behind POST /predict_sentiment.
FROM python:3.13.5-slim

# One BLAS thread, set before Python starts, so that numpy reads it when it is first
# imported. Requests are single rows and never reach BLAS: with twelve threads neither the
# latency nor the memory changed measurably, so this only fixes the configuration whatever
# the host is.
ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# pip reads PIP_INDEX_URL; pass --build-arg PIP_INDEX_URL=<index> to build from another one.
ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# jieba's dictionary cache, built into the image. Left to itself, jieba writes it under the
# system's temporary directory the first time it runs, and a container whose root filesystem
# is read-only and has no temporary directory cannot start at all. sentiment/text.py looks
# for it here first. mkstemp makes the file readable by its owner only, so open it up.
RUN mkdir -p /app/.cache \
    && TMPDIR=/app/.cache python -c "import jieba; jieba.initialize()" \
    && chmod 644 /app/.cache/jieba.cache

# The package with the training entry and the service, the tests, and the Artifact.
COPY . .

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 5020
# The service. CMD, not ENTRYPOINT, so that `docker run <image> python ... sentiment/train.py`
# retrains in the same environment without an --entrypoint override.
CMD ["python", "-I", "-X", "utf8", "sentiment/serve.py"]
