from pathlib import Path
from normproof.ingest import parse_articles, split_paragraphs, write_chunks
from normproof.index import embed_text
from normproof.retrieve import cosine_similarity

def test_parse_articles_extracts_first_article():
    source_file = Path(
        "data/raw/gdpr_consolidated_20260504_en.html"
    )

    articles = parse_articles(source_file)

    assert articles
    assert articles[0]["article_number"] == "1"
    assert articles[0]["paragraphs"]
    assert articles[0]["paragraphs"][0]

def test_parse_articles_supports_german_articles():
    source_file = Path(
        "data/raw/gdpr_consolidated_20260504_de.html"
    )

    articles = parse_articles(source_file)

    assert articles
    assert articles[0]["article_number"] == "1"
    assert articles[0]["paragraphs"]

def test_split_paragraphs_creates_metadata():
    source_file = Path(
        "data/raw/gdpr_consolidated_20260504_en.html"
    )

    articles = parse_articles(source_file)

    chunks = split_paragraphs(
        articles,
        regulation="gdpr",
        language="en",
        source_file=source_file.name,
    )

    assert chunks
    assert chunks[0]["chunk_id"] == (
        "gdpr-en-article-1-paragraph-1"
    )
    assert chunks[0]["regulation"] == "gdpr"
    assert chunks[0]["language"] == "en"
    assert chunks[0]["article"] == "1"
    assert chunks[0]["paragraph"] == "1"
    assert chunks[0]["text"]
    assert chunks[0]["source_file"] == source_file.name


def test_write_chunks_creates_jsonl(tmp_path):
    chunks = [
        {
            "chunk_id": "gdpr-en-article-1-paragraph-1",
            "regulation": "gdpr",
            "language": "en",
            "article": "1",
            "paragraph": "1",
            "text": "Example legal text.",
            "source_file": "example.html",
        }
    ]

    output_file = tmp_path / "nested" / "chunks.jsonl"

    write_chunks(chunks, output_file)

    assert output_file.exists()

    lines = output_file.read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(lines) == 1
    assert '"chunk_id": "gdpr-en-article-1-paragraph-1"' in lines[0]

def test_cosine_similarity_identical_vectors():
    result = cosine_similarity(
        [1.0, 0.0],
        [1.0, 0.0],
    )

    assert result == 1.0


def test_cosine_similarity_orthogonal_vectors():
    result = cosine_similarity(
        [1.0, 0.0],
        [0.0, 1.0],
    )

    assert result == 0.0