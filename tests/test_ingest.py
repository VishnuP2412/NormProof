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
    assert articles[0]["paragraph_numbers"][0] == "1"
    assert len(articles[0]["paragraph_numbers"]) == len(
        articles[0]["paragraphs"]
    )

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


def test_parse_articles_keeps_actual_numbers_and_joins_subparagraphs():
    source_files = [
        Path("data/raw/ai_act_consolidated_20260727_en.html"),
        Path("data/raw/ai_act_consolidated_20260727_de.html"),
    ]

    for source_file in source_files:
        articles = {
            article["article_number"]: article
            for article in parse_articles(source_file)
        }
        article_2 = articles["2"]
        article_3 = articles["3"]
        article_6 = articles["6"]
        assert {"4a", "60a", "75a", "75b", "75c", "75d"} <= articles.keys()

        assert article_2["paragraph_numbers"][:4] == ["1", "2", "3", "4"]
        paragraph_2_3 = article_2["paragraphs"][
            article_2["paragraph_numbers"].index("3")
        ].lower()
        assert "military" in paragraph_2_3 or "militär" in paragraph_2_3

        paragraph_3_1 = article_3["paragraphs"][
            article_3["paragraph_numbers"].index("1")
        ]
        assert "AI system" in paragraph_3_1 or "KI-System" in paragraph_3_1
        assert "definitions apply" not in paragraph_3_1.lower()

        assert article_6["paragraph_numbers"][:6] == [
            "1",
            "1a",
            "1b",
            "1c",
            "2",
            "3",
        ]
        paragraph_6_2 = article_6["paragraphs"][
            article_6["paragraph_numbers"].index("2")
        ]
        assert "Annex III" in paragraph_6_2 or "Anhang" in paragraph_6_2


def test_split_paragraphs_uses_actual_number_labels():
    chunks = split_paragraphs(
        [
            {
                "article_number": "6",
                "paragraphs": ["Amended clause."],
                "paragraph_numbers": ["1a"],
            }
        ],
        regulation="ai_act",
        language="en",
        source_file="ai_act.html",
    )

    assert chunks[0]["chunk_id"] == "ai_act-en-article-6-paragraph-1a"
    assert chunks[0]["paragraph"] == "1a"


def test_split_paragraphs_preserves_suffixed_article_numbers():
    chunks = split_paragraphs(
        [
            {
                "article_number": "75a",
                "paragraphs": ["Amended clause."],
                "paragraph_numbers": ["1"],
            }
        ],
        regulation="ai_act",
        language="en",
        source_file="ai_act.html",
    )

    assert chunks[0]["chunk_id"] == "ai_act-en-article-75a-paragraph-1"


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