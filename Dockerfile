# Render Free Tier (Web Service, 512MB RAM) Docker image for Araya (아라야)
FROM python:3.11-slim

# MALLOC_ARENA_MAX=2 reduces glibc heap fragmentation inside Render Free 512MB RAM containers
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=10000

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libopus0 \
    libopus-dev \
    libsodium23 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

RUN mkdir -p /app/data /app/tmp/audio \
    && useradd --create-home --shell /bin/bash araya \
    && chown -R araya:araya /app

USER araya

EXPOSE 10000

CMD ["python", "main.py"]
