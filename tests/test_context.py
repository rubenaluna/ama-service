import chromadb
import pytest

from src.scripts import context


class FakeOpenAI:
    """Deterministic stand-in for the OpenAI client (no network)."""

    def __init__(self):
        self.calls = 0
        self.embeddings = self

    def create(self, model, input):
        self.calls += 1
        data = [type("E", (), {"embedding": [float(len(t)), 1.0, 0.0]})() for t in input]
        return type("R", (), {"data": data})()


def test_chunk_text_overlaps_and_covers_everything():
    words = [f"w{i}" for i in range(25)]
    chunks = list(context.chunk_text(" ".join(words), size=10, overlap=2))
    assert chunks[0].split() == words[:10]
    assert chunks[1].split()[:2] == words[8:10]  # overlap
    assert chunks[-1].split()[-1] == "w24"  # nothing dropped


def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        list(context.chunk_text("a b c", size=5, overlap=5))


@pytest.mark.parametrize("bad", ["", "http://x/y", "s3://bucket", "s3:///key"])
def test_parse_s3_uri_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        context.parse_s3_uri(bad)


def test_parse_s3_uri():
    assert context.parse_s3_uri("s3://my-bucket/path/context.md") == (
        "my-bucket",
        "path/context.md",
    )


def test_build_collection_is_rerunnable_and_replaces_content(tmp_path):
    chroma = chromadb.PersistentClient(path=str(tmp_path))
    client = FakeOpenAI()

    n1 = context.build_collection("alpha " * 600, client, chroma)
    n2 = context.build_collection("beta gamma delta", client, chroma)  # re-run

    assert n1 > 1 and n2 == 1
    col = chroma.get_collection("context")
    assert col.count() == 1
    assert col.get()["documents"] == ["beta gamma delta"]


def test_build_collection_rejects_empty_source(tmp_path):
    chroma = chromadb.PersistentClient(path=str(tmp_path))
    with pytest.raises(SystemExit):
        context.build_collection("   \n ", FakeOpenAI(), chroma)


def test_read_source_prefers_s3_and_falls_back_to_file(monkeypatch, tmp_path):
    f = tmp_path / "ctx.md"
    f.write_text("from file")
    monkeypatch.delenv("CONTEXT_S3_URI", raising=False)
    monkeypatch.setenv("CONTEXT_FILE_PATH", str(f))
    assert context.read_source() == "from file"

    import boto3

    class FakeS3:
        def get_object(self, Bucket, Key):
            assert (Bucket, Key) == ("b", "k.md")
            return {"Body": type("B", (), {"read": lambda s: b"from s3"})()}

    monkeypatch.setattr(boto3, "client", lambda name: FakeS3())
    monkeypatch.setenv("CONTEXT_S3_URI", "s3://b/k.md")
    assert context.read_source() == "from s3"


def test_read_source_without_config_exits(monkeypatch):
    monkeypatch.delenv("CONTEXT_S3_URI", raising=False)
    monkeypatch.delenv("CONTEXT_FILE_PATH", raising=False)
    with pytest.raises(SystemExit):
        context.read_source()
