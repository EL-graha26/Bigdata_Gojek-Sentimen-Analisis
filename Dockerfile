FROM python:3.12-slim

# Instal Java (dibutuhkan PySpark) serta font/compiler dasar untuk wordcloud
RUN apt-get update && apt-get install -y --no-install-recommends \
    default-jre-headless \
    procps \
    curl \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/default-java
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# [SENTUHAN MANUAL] Jika Anda menambahkan dependensi baru di requirements.txt,
# bangun ulang image dengan: docker compose build --no-cache
COPY . .
