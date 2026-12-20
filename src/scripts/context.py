"""Build the Chroma ``context`` collection used for retrieval.

The source text is read from a private S3 object (``CONTEXT_S3_URI``, e.g.
``s3://my-bucket/context.md``) or, for local development, from a file
(``CONTEXT_FILE_PATH``). The source is never stored in this repository.

Safe to re-run: the collection is replaced on every run, so it always reflects
the current source file.

    python -m src.scripts.context
"""

import logging
import os
from collections.abc import Iterator
from urllib.parse import urlparse

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

logger = logging.getLogger(__name__)

COLLECTION_NAME = "context"
EMBEDDING_MODEL = "text-embedding-3-small"
CHUNK_WORDS = 500
CHUNK_OVERLAP_WORDS = 50
EMBED_BATCH_SIZE = 64


def chunk_text(
    text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP_WORDS
) -> Iterator[str]:
    """Yield word-based chunks of ``size`` words, overlapping by ``overlap``."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    step = size - overlap
    for start in range(0, len(words), step):
        yield " ".join(words[start : start + size])
        if start + size >= len(words):
            break


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """Split ``s3://bucket/key`` into ``(bucket, key)``."""
    parsed = urlparse(uri)
    key = parsed.path.lstrip("/")
    if parsed.scheme != "s3" or not parsed.netloc or not key:
        raise ValueError(f"Expected an S3 URI like s3://bucket/key, got: {uri!r}")
    return parsed.netloc, key


def read_source() -> str:
    """Read the context text from S3 (preferred) or a local file."""
    s3_uri = os.getenv("CONTEXT_S3_URI")
    file_path = os.getenv("CONTEXT_FILE_PATH")

    if s3_uri:
        import boto3  # imported lazily so local-file runs don't need AWS config

        bucket, key = parse_s3_uri(s3_uri)
        logger.info("Reading context from s3://%s/%s", bucket, key)
        obj = boto3.client("s3").get_object(Bucket=bucket, Key=key)
        return obj["Body"].read().decode("utf-8")

    if file_path:
        logger.info("Reading context from %s", file_path)
        with open(file_path, encoding="utf-8") as f:
            return f.read()

    raise SystemExit(
        "No context source configured. Set CONTEXT_S3_URI (s3://bucket/key) "
        "or CONTEXT_FILE_PATH."
    )


def build_collection(text: str, openai_client, chroma_client) -> int:
    """Replace the ``context`` collection with embeddings of ``text``.

    Returns the number of chunks stored.
    """
    chunks = list(chunk_text(text))
    if not chunks:
        raise SystemExit("The context source is empty; nothing to embed.")

    embeddings: list[list[float]] = []
    for i in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[i : i + EMBED_BATCH_SIZE]
        response = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        embeddings.extend(item.embedding for item in response.data)

    existing = {getattr(c, "name", c) for c in chroma_client.list_collections()}
    if COLLECTION_NAME in existing:
        chroma_client.delete_collection(COLLECTION_NAME)

    collection = chroma_client.create_collection(COLLECTION_NAME)
    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        embeddings=embeddings,
        documents=chunks,
    )
    return len(chunks)


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s:%(name)s:%(levelname)s: %(message)s"
    )
    text = read_source()
    count = build_collection(
        text,
        OpenAI(api_key=os.getenv("OPENAI_API_KEY")),
        chromadb.PersistentClient(),
    )
    logger.info("Stored %d chunks.", count)


if __name__ == "__main__":
    main()
