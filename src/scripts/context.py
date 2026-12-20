"""Load the private context file and turn it into a Chroma collection.

The source text is read from a private S3 object (``CONTEXT_S3_URI``, e.g.
``s3://my-bucket/context.md``) or, for local development, from a file
(``CONTEXT_FILE_PATH``). The source is never stored in this repository.

Retrieval quality depends on chunking, so Markdown is split along its own
structure: every chunk is a run of whole paragraphs/bullets from a single
section, prefixed with the section's heading path (for example
``Professional Experience > Worlds - Software Engineer``). Embeddings come from
Chroma's built-in local model, so no embedding API or key is needed.
"""

import logging
import os
import re
from collections.abc import Iterator
from urllib.parse import urlparse

COLLECTION_NAME = "context"
CHUNK_WORDS = 500
CHUNK_OVERLAP_WORDS = 50
SECTION_MAX_WORDS = 180

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")

logger = logging.getLogger(__name__)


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


def _pack_lines(lines: list[str], max_words: int) -> Iterator[str]:
    """Greedily pack whole lines into blocks of at most ``max_words`` words.

    A single line longer than the limit becomes its own block rather than
    being cut mid-sentence.
    """
    block: list[str] = []
    count = 0
    for line in lines:
        n = len(line.split())
        if block and count + n > max_words:
            yield "\n".join(block)
            block, count = [], 0
        block.append(line)
        count += n
    if block:
        yield "\n".join(block)


def chunk_markdown(text: str, max_words: int = SECTION_MAX_WORDS) -> Iterator[str]:
    """Yield chunks that follow the Markdown heading structure.

    Each chunk starts with its heading path (level 2 and below) so it still
    makes sense when retrieved on its own. Text without headings falls back to
    plain paragraph packing.
    """
    path: list[tuple[int, str]] = []
    body: list[str] = []

    def flush() -> Iterator[str]:
        lines = [ln.strip() for ln in body if ln.strip()]
        body.clear()
        if not lines:
            return
        title = " > ".join(t for _, t in path)
        for block in _pack_lines(lines, max_words):
            yield f"{title}\n{block}" if title else block

    for raw in text.splitlines():
        m = _HEADING.match(raw)
        if not m:
            body.append(raw)
            continue
        yield from flush()
        level, title = len(m.group(1)), m.group(2).strip()
        while path and path[-1][0] >= level:
            path.pop()
        if level >= 2:
            path.append((level, title))
    yield from flush()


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


def build_collection(text: str, chroma_client, embedding_function=None):
    """Replace the ``context`` collection with chunks of ``text``.

    Chroma embeds the documents itself (its default local model unless
    ``embedding_function`` is given). Safe to call repeatedly: an existing
    collection is dropped first. Returns the collection.
    """
    chunks = list(chunk_markdown(text))
    if not chunks:
        raise SystemExit("The context source is empty; nothing to embed.")

    existing = {getattr(c, "name", c) for c in chroma_client.list_collections()}
    if COLLECTION_NAME in existing:
        chroma_client.delete_collection(COLLECTION_NAME)

    kwargs = {"embedding_function": embedding_function} if embedding_function else {}
    collection = chroma_client.create_collection(COLLECTION_NAME, **kwargs)
    collection.add(ids=[f"chunk_{i}" for i in range(len(chunks))], documents=chunks)
    logger.info("Indexed %d chunks.", len(chunks))
    return collection
