from normproof.baseline import build_prompt


def test_build_prompt_contains_question_and_evidence():
    chunks = [
        {
            "chunk_id": "gdpr-en-article-1-paragraph-1",
            "regulation": "gdpr",
            "language": "en",
            "article": "1",
            "paragraph": "1",
            "text": "Example legal text.",
        }
    ]

    prompt = build_prompt(
        "What does the GDPR regulate?",
        chunks,
    )

    assert "What does the GDPR regulate?" in prompt
    assert "gdpr-en-article-1-paragraph-1" in prompt
    assert "Example legal text." in prompt