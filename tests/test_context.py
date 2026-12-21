import pytest

from src.scripts import context

SAMPLE = """# Title

Intro line that is not under a level-2 heading.

## Experience

### Acme - Engineer
- Built the billing API in Java.
- Cut onboarding time by 50%.

### Initech - Intern
Wrote a Unity simulator.

## Hobbies
Music and lifting.
"""


def test_chunk_text_overlaps_and_covers_everything():
    words = [f"w{i}" for i in range(25)]
    chunks = list(context.chunk_text(" ".join(words), size=10, overlap=2))
    assert chunks[0].split() == words[:10]
    assert chunks[1].split()[:2] == words[8:10]
    assert chunks[-1].split()[-1] == "w24"


def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        list(context.chunk_text("a b c", size=5, overlap=5))


def test_chunk_markdown_prefixes_heading_path_and_splits_by_section():
    chunks = list(context.chunk_markdown(SAMPLE))
    assert any(c.startswith("Experience > Acme - Engineer\n- Built the billing") for c in chunks)
    assert any(c.startswith("Experience > Initech - Intern\nWrote") for c in chunks)
    assert any(c.startswith("Hobbies\nMusic") for c in chunks)
    # sibling sections never share a chunk
    assert not any("Acme" in c and "Initech" in c for c in chunks)
    # text under the level-1 title has no path prefix
    assert any(c.startswith("Intro line") for c in chunks)


def test_chunk_markdown_packs_whole_lines_without_cutting_them():
    lines = [f"item {i} " + "word " * 20 for i in range(10)]
    chunks = list(context.chunk_markdown("## S\n" + "\n".join(lines), max_words=50))
    assert len(chunks) > 1
    body = "\n".join(c.split("\n", 1)[1] for c in chunks)
    assert body.split("\n") == [ln.strip() for ln in lines]


def test_chunk_markdown_keeps_one_overlong_line_whole():
    long_line = "word " * 300
    chunks = list(context.chunk_markdown(f"## S\n{long_line}", max_words=50))
    assert len(chunks) == 1


@pytest.mark.parametrize("bad", ["", "http://x/y", "s3://bucket", "s3:///key"])
def test_parse_s3_uri_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        context.parse_s3_uri(bad)


def test_parse_s3_uri():
    assert context.parse_s3_uri("s3://my-bucket/path/context.md") == (
        "my-bucket",
        "path/context.md",
    )


def test_build_collection_is_rerunnable_and_replaces_content(chroma, embedder):
    first = context.build_collection(SAMPLE, chroma, embedder)
    n_first = first.count()
    second = context.build_collection("## Only\nOne short section.", chroma, embedder)
    assert n_first > 1
    assert second.count() == 1


def test_build_collection_rejects_empty_source(chroma, embedder):
    with pytest.raises(SystemExit):
        context.build_collection("   \n", chroma, embedder)


def test_read_source_prefers_s3_and_falls_back_to_file(monkeypatch, tmp_path):
    f = tmp_path / "ctx.md"
    f.write_text("from file", encoding="utf-8")
    monkeypatch.delenv("CONTEXT_S3_URI", raising=False)
    monkeypatch.setenv("CONTEXT_FILE_PATH", str(f))
    assert context.read_source() == "from file"

    class Body:
        def read(self):
            return b"from s3"

    class FakeS3:
        def get_object(self, Bucket, Key):
            assert (Bucket, Key) == ("b", "k.md")
            return {"Body": Body()}

    import boto3

    monkeypatch.setattr(boto3, "client", lambda name: FakeS3())
    monkeypatch.setenv("CONTEXT_S3_URI", "s3://b/k.md")
    assert context.read_source() == "from s3"


def test_read_source_without_config_exits(monkeypatch):
    monkeypatch.delenv("CONTEXT_S3_URI", raising=False)
    monkeypatch.delenv("CONTEXT_FILE_PATH", raising=False)
    with pytest.raises(SystemExit):
        context.read_source()
