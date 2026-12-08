FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# poppler-utils gives us pdftotext -layout, which preserves the book's
# table columns and the text drawn inside figures.
RUN apt-get update \
 && apt-get install -y --no-install-recommends poppler-utils \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ranges are documented in requirements.txt; the build uses exact pins
COPY requirements.lock.txt .
RUN pip install -r requirements.lock.txt

COPY . .
RUN mkdir -p /app/index

# Build the index at image-build time so `docker compose up` just works.
RUN python -m app.ingest

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
