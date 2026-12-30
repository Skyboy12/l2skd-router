FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends ffmpeg curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --home-dir /app --shell /usr/sbin/nologin l2skd

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip -q && pip install -r requirements.txt -q

COPY src ./src

RUN mkdir -p /app/data \
    && chown -R l2skd:l2skd /app \
    && chmod 700 /app/data

USER l2skd

ENV PYTHONPATH=/app/src \
    HOST=0.0.0.0 \
    PORT=8000 \
    DB_PATH=/app/data/router.db

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "l2skd_router.main:app", "--host", "0.0.0.0", "--port", "8000"]
