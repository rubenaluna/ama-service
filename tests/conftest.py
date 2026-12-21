import hashlib

import chromadb
import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings


class HashEmbedding(EmbeddingFunction[Documents]):
    """Deterministic bag-of-words embedder: shared words => similar vectors."""

    def __init__(self):
        pass

    def __call__(self, input: Documents) -> Embeddings:
        out = []
        for text in input:
            vec = [0.0] * 64
            for word in text.lower().split():
                vec[int(hashlib.md5(word.strip(".,:?!").encode()).hexdigest(), 16) % 64] += 1.0
            out.append(vec)
        return out

    @staticmethod
    def name() -> str:
        return "hash-embedding"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return HashEmbedding()


@pytest.fixture
def embedder():
    return HashEmbedding()


@pytest.fixture
def chroma():
    return chromadb.EphemeralClient()
