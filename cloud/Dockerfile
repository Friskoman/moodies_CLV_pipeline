FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Build context is cloud/ — everything the container needs is co-located here.
COPY pipeline/  ./pipeline/
COPY channel/   ./channel/
COPY dashboard/ ./dashboard/
COPY shared/    ./shared/

WORKDIR /app/pipeline
CMD ["python", "-u", "pipeline.py"]
