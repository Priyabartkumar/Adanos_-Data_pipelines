FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# Installed before the source so a code change does not reinstall torch.
COPY requirements.txt .
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc g++ \
 && pip install --no-cache-dir -r requirements.txt \
 && apt-get purge -y gcc g++ \
 && apt-get autoremove -y \
 && rm -rf /var/lib/apt/lists/*

COPY adanos/ ./adanos/
COPY sql/ ./sql/
COPY data/ ./data/

# Run unprivileged; /models must be writable for the first model download.
RUN useradd --create-home --uid 10001 adanos \
 && mkdir -p /models && chown -R adanos:adanos /models /app
USER adanos

CMD ["python", "-m", "adanos", "serve"]
