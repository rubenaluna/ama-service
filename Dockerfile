FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake Chroma's local embedding model into the image so startup never
# downloads it.
ENV HOME=/opt/home
RUN mkdir -p /opt/home && python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction as D; D()(['warm up'])"

COPY src ./src

ENV PORT=8000 ANONYMIZED_TELEMETRY=False
EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn src.main:app --host 0.0.0.0 --port ${PORT}"]
