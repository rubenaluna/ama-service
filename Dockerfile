# AWS Lambda container image. The Lambda Web Adapter extension lets the normal
# ASGI app run unchanged on Lambda (including streamed responses); the same
# image also runs locally with `docker run -p 8080:8080`.
FROM public.ecr.aws/docker/library/python:3.13-slim

COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake Chroma's local embedding model into the image so cold starts don't
# download it. HOME is read-only on Lambda, so point it at a baked directory.
ENV HOME=/opt/home
RUN mkdir -p /opt/home && python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction as D; D()(['warm up'])"

COPY src ./src

ENV PORT=8080 \
    AWS_LWA_PORT=8080 \
    AWS_LWA_INVOKE_MODE=response_stream \
    AWS_LWA_READINESS_CHECK_PATH=/health \
    ANONYMIZED_TELEMETRY=False \
    HF_HOME=/tmp/hf

EXPOSE 8080
CMD ["python", "-m", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8080"]
