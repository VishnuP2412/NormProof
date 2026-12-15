import pytest
import json
from pathlib import Path
from normproof.retrieve import (
    cosine_similarity,
    follow_reference,
    get_article,
    load_index,
)


def test_cosine_similarity_identical_vectors():
    result = cosine_similarity(
        [1.0, 0.0],
        [1.0, 0.0],
    )

    assert result == pytest.approx(1.0)

def test_cosine_similarity_orthogonal_vectors():
    result = cosine_similarity(
        [1.0, 0.0],
        [0.0, 1.0],
    )

    assert result == pytest.approx(0.0)

def test_cosine_similarity_rejects_different_dimensions():
    with pytest.raises(ValueError):
        cosine_similarity(
            [1.0, 0.0],
            [1.0],
        )

def test_cosine_similarity_rejects_zero_vector():
    with pytest.raises(ValueError):
        cosine_similarity(
            [0.0, 0.0],
            [1.0, 0.0],
        )


def test_load_index_caches_parsing_and_invalidates_when_file_changes(
    tmp_path,
    monkeypatch,
):
    index_file = tmp_path / "index.jsonl"
    index_file.write_text(
        '{"chunk_id":"first","embedding":[0.1]}\n',
        encoding="utf-8",
    )
    parsed_lines = []
    original_loads = json.loads

    def counting_loads(line):
        parsed_lines.append(line)
        return original_loads(line)

    monkeypatch.setattr("normproof.retrieve.json.loads", counting_loads)

    first = load_index(index_file)
    first[0]["chunk_id"] = "mutated copy"
    first[0]["embedding"][0] = 9.0
    second = load_index(index_file)

    assert second == [{"chunk_id": "first", "embedding": [0.1]}]
    assert parsed_lines == ['{"chunk_id":"first","embedding":[0.1]}\n']

    index_file.write_text('{"chunk_id":"updated index"}\n', encoding="utf-8")

    assert load_index(index_file) == [{"chunk_id": "updated index"}]
    assert parsed_lines == [
        '{"chunk_id":"first","embedding":[0.1]}\n',
        '{"chunk_id":"updated index"}\n',
    ]


def test_get_article_returns_matching_paragraphs_in_numeric_order(tmp_path):
    records = [
        {
            "chunk_id": "gdpr-en-article-5-paragraph-10",
            "regulation": "gdpr",
            "language": "en",
            "article": "5",
            "paragraph": "10",
            "text": "Paragraph ten",
            "source_file": "gdpr.html",
        },
        {
            "chunk_id": "gdpr-en-article-5-paragraph-2",
            "regulation": "gdpr",
            "language": "en",
            "article": "5",
            "paragraph": "2",
            "text": "Paragraph two",
            "source_file": "gdpr.html",
        },
        {
            "chunk_id": "ai-act-en-article-5-paragraph-1",
            "regulation": "ai_act",
            "language": "en",
            "article": "5",
            "paragraph": "1",
            "text": "Wrong regulation",
            "source_file": "ai-act.html",
        },
    ]

    index_file = tmp_path / "index.jsonl"

    with index_file.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")

    result = get_article(
        index_path=index_file,
        article="5",
        language="en",
        regulation="gdpr",
    )

    assert [chunk["paragraph"] for chunk in result] == ["2", "10"]
    assert [chunk["chunk_id"] for chunk in result] == [
        "gdpr-en-article-5-paragraph-2",
        "gdpr-en-article-5-paragraph-10",
    ]
    assert result[0]["text"] == "Paragraph two"


def test_get_article_handles_suffixed_article_and_paragraph_numbers(tmp_path):
    records = [
        {
            "chunk_id": "ai_act-en-article-4a-paragraph-1a",
            "regulation": "ai_act",
            "language": "en",
            "article": "4a",
            "paragraph": "1a",
            "text": "Paragraph one a",
        },
        {
            "chunk_id": "ai_act-en-article-4a-paragraph-1",
            "regulation": "ai_act",
            "language": "en",
            "article": "4a",
            "paragraph": "1",
            "text": "Paragraph one",
        },
        {
            "chunk_id": "ai_act-en-article-4a-paragraph-2",
            "regulation": "ai_act",
            "language": "en",
            "article": "4a",
            "paragraph": "2",
            "text": "Paragraph two",
        },
    ]
    index_file = tmp_path / "index.jsonl"
    index_file.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    result = get_article(index_file, "4A", "en", "ai_act")

    assert [chunk["paragraph"] for chunk in result] == ["1", "1a", "2"]

def test_get_article_invalid_regulation(tmp_path):
    records = [
        {
            "chunk_id": "gdpr-en-article-5-paragraph-10",
            "regulation": "gdpr",
            "language": "en",
            "article": "5",
            "paragraph": "10",
            "text": "Paragraph ten",
            "source_file": "gdpr.html",
        },
        {
            "chunk_id": "gdpr-en-article-5-paragraph-2",
            "regulation": "gdpr",
            "language": "en",
            "article": "5",
            "paragraph": "2",
            "text": "Paragraph two",
            "source_file": "gdpr.html",
        },
        {
            "chunk_id": "ai-act-en-article-5-paragraph-1",
            "regulation": "ai_act",
            "language": "en",
            "article": "5",
            "paragraph": "1",
            "text": "Wrong regulation",
            "source_file": "ai-act.html",
        },
    ]

    index_file = tmp_path / "index.jsonl"

    with index_file.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")
    with pytest.raises(ValueError,match="Invalid regulation parameter. Agent supports only GDPR and AI_ACT."):
        result = get_article(
            index_path=index_file,
            article="5",
            language="en",
            regulation="labmanual",
        )

def test_get_article_empty_regulation(tmp_path):
    records = [
        {
            "chunk_id": "gdpr-en-article-5-paragraph-10",
            "regulation": "gdpr",
            "language": "en",
            "article": "5",
            "paragraph": "10",
            "text": "Paragraph ten",
            "source_file": "gdpr.html",
        },
        {
            "chunk_id": "gdpr-en-article-5-paragraph-2",
            "regulation": "gdpr",
            "language": "en",
            "article": "5",
            "paragraph": "2",
            "text": "Paragraph two",
            "source_file": "gdpr.html",
        },
        {
            "chunk_id": "ai-act-en-article-5-paragraph-1",
            "regulation": "ai_act",
            "language": "en",
            "article": "5",
            "paragraph": "1",
            "text": "Wrong regulation",
            "source_file": "ai-act.html",
        },
    ]

    index_file = tmp_path / "index.jsonl"

    with index_file.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")
    with pytest.raises(ValueError,match="Empty regulation parameter is not allowed. Pass a valid regulation parameter"):
        result = get_article(
            index_path=index_file,
            article="5",
            language="en",
            regulation="",
        )

def test_get_article_invalid_language(tmp_path):
    records = [
        {
            "chunk_id": "gdpr-en-article-5-paragraph-10",
            "regulation": "gdpr",
            "language": "en",
            "article": "5",
            "paragraph": "10",
            "text": "Paragraph ten",
            "source_file": "gdpr.html",
        },
        {
            "chunk_id": "gdpr-en-article-5-paragraph-2",
            "regulation": "gdpr",
            "language": "en",
            "article": "5",
            "paragraph": "2",
            "text": "Paragraph two",
            "source_file": "gdpr.html",
        },
        {
            "chunk_id": "ai-act-en-article-5-paragraph-1",
            "regulation": "ai_act",
            "language": "en",
            "article": "5",
            "paragraph": "1",
            "text": "Wrong regulation",
            "source_file": "ai-act.html",
        },
    ]

    index_file = tmp_path / "index.jsonl"

    with index_file.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")
    with pytest.raises(ValueError,match="Invalid language parameter. Agent only supports De and En languages"):
        result = get_article(
            index_path=index_file,
            article="5",
            language="hd",
            regulation="gdpr",
        )

def test_get_article_empty_language(tmp_path):
    records = [
        {
            "chunk_id": "gdpr-en-article-5-paragraph-10",
            "regulation": "gdpr",
            "language": "en",
            "article": "5",
            "paragraph": "10",
            "text": "Paragraph ten",
            "source_file": "gdpr.html",
        },
        {
            "chunk_id": "gdpr-en-article-5-paragraph-2",
            "regulation": "gdpr",
            "language": "en",
            "article": "5",
            "paragraph": "2",
            "text": "Paragraph two",
            "source_file": "gdpr.html",
        },
        {
            "chunk_id": "ai-act-en-article-5-paragraph-1",
            "regulation": "ai_act",
            "language": "en",
            "article": "5",
            "paragraph": "1",
            "text": "Wrong regulation",
            "source_file": "ai-act.html",
        },
    ]

    index_file = tmp_path / "index.jsonl"

    with index_file.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")
    with pytest.raises(ValueError,match="Empty language parameter is not allowed. Pass a valid language parameter"):
        result = get_article(
            index_path=index_file,
            article="5",
            language="",
            regulation="gdpr",
        )


def write_test_index(tmp_path):
    records = [
        {
            "chunk_id": "gdpr-en-article-5-paragraph-2",
            "regulation": "gdpr",
            "language": "en",
            "article": "5",
            "paragraph": "2",
            "text": "Paragraph two",
            "source_file": "gdpr.html",
            "embedding": [1.0, 0.0],
        },
        {
            "chunk_id": "gdpr-en-article-5-paragraph-1",
            "regulation": "gdpr",
            "language": "en",
            "article": "5",
            "paragraph": "10",
            "text": "Paragraph ten",
            "source_file": "gdpr.html",
            "embedding": [1.0, 0.0],
        },
        {
        "chunk_id": "gdpr-en-article-1-paragraph-1",
        "regulation": "gdpr",
        "language": "en",
        "article": "1",
        "paragraph": "1",
        "text": "Source provision referring to Article 5.",
        "source_file": "gdpr.html",
        "embedding": [1.0, 0.0],
        },
    ]

    index_file = tmp_path / "index.jsonl"

    with index_file.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")

    return index_file


def test_get_article_rejects_missing_article(tmp_path):
    index_file = write_test_index(tmp_path)

    with pytest.raises(ValueError, match="could not be found"):
        get_article(
            index_path=index_file,
            article="99",
            language="en",
            regulation="gdpr",
        )

def test_get_article_rejects_non_numeric_article(tmp_path):
    index_file = write_test_index(tmp_path)

    with pytest.raises(ValueError, match="optional letter suffix"):
        get_article(
            index_path=index_file,
            article="abc",
            language="en",
            regulation="gdpr",
        )

def test_get_article_rejects_non_string_article(tmp_path):
    index_file = write_test_index(tmp_path)

    with pytest.raises(TypeError, match="Need a string type"):
        get_article(
            index_path=index_file,
            article=5,
            language="en",
            regulation="gdpr",
        )

def test_get_article_rejects_string_index_path():
    with pytest.raises(TypeError, match="Enter path"):
        get_article(
            index_path="data/processed/index.jsonl",
            article="5",
            language="en",
            regulation="gdpr",
        )

def test_get_article_preserves_metadata(tmp_path):
    index_file = write_test_index(tmp_path)

    result = get_article(
        index_path=index_file,
        article="5",
        language="en",
        regulation="gdpr",
    )

    assert result[0] == {
        "chunk_id": "gdpr-en-article-5-paragraph-2",
        "regulation": "gdpr",
        "language": "en",
        "article": "5",
        "paragraph": "2",
        "text": "Paragraph two",
        "source_file": "gdpr.html",
        "embedding": [1.0, 0.0],
    }


def test_follow_reference_retrieves_target_article_using_source_metadata(tmp_path):
    index_file = write_test_index(tmp_path)

    result = follow_reference(
        index_path=index_file,
        source_chunk_id="gdpr-en-article-1-paragraph-1",
        target_article_number="5",
    )

    assert result["source_chunk_id"] == "gdpr-en-article-1-paragraph-1"
    assert result["target_article"] == "5"
    assert [chunk["paragraph"] for chunk in result["retrieved_chunks"]] == [
        "2",
        "10",
    ]


def test_follow_reference_accepts_suffixed_source_chunk_labels(tmp_path):
    index_file = tmp_path / "index.jsonl"
    records = [
        {
            "chunk_id": "ai_act-en-article-4a-paragraph-1a",
            "regulation": "ai_act",
            "language": "en",
            "article": "4a",
            "paragraph": "1a",
            "text": "Source paragraph.",
        },
        {
            "chunk_id": "ai_act-en-article-5-paragraph-1",
            "regulation": "ai_act",
            "language": "en",
            "article": "5",
            "paragraph": "1",
            "text": "Target paragraph.",
        },
    ]
    index_file.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    result = follow_reference(
        index_file,
        "ai_act-en-article-4a-paragraph-1a",
        "5",
    )

    assert result["retrieved_chunks"][0]["text"] == "Target paragraph."


def test_follow_reference_rejects_unknown_source_chunk(tmp_path):
    index_file = write_test_index(tmp_path)

    with pytest.raises(ValueError, match="Source chunk not found"):
        follow_reference(
            index_path=index_file,
            source_chunk_id="gdpr-en-article-43-paragraph-1",
            target_article_number="5",
        )

def test_follow_reference_rejects_missing_target_article(tmp_path):
    index_file = write_test_index(tmp_path)

    with pytest.raises(ValueError, match="could not be found"):
        follow_reference(
            index_path=index_file,
            source_chunk_id="gdpr-en-article-1-paragraph-1",
            target_article_number="99",
        )


