import pytest

from normproof.verify import (
    VerificationError,
    build_verification_prompt,
    verification_response_schema,
    verify_answer,
)


CHUNK = {
    "chunk_id": "gdpr-en-article-33-paragraph-1",
    "regulation": "gdpr",
    "language": "en",
    "article": "33",
    "paragraph": "1",
    "text": "The controller shall notify the supervisory authority.",
}


def judgement(*claims):
    return {
        "claims": [
            {
                "claim_id": f"claim_{index}",
                "supported": item["supported"],
                "evidence_chunk_ids": item["evidence_chunk_ids"],
                "reason": item["reason"],
            }
            for index, item in enumerate(claims, start=1)
        ]
    }


def claim(text, supported, chunk_ids=(), reason=""):
    return {
        "claim": text,
        "supported": supported,
        "evidence_chunk_ids": list(chunk_ids),
        "reason": reason,
    }


def test_verify_answer_accepts_supported_claim_and_exact_evidence_citation():
    answer = (
        "The controller must notify the supervisory authority "
        "[gdpr Article 33 paragraph 1]."
    )

    result = verify_answer(
        answer,
        [CHUNK],
        judgement(
            claim(
                "The controller must notify the supervisory authority.",
                True,
                [CHUNK["chunk_id"]],
                "The paragraph states this duty.",
            )
        ),
    )

    assert result["status"] == "verified"
    assert result["answer"] == answer
    assert result["claims"][0]["supported"] is True
    assert result["citation_errors"] == []


def test_verify_answer_keeps_supported_claims_and_labels_unverified_claims():
    answer = (
        "The controller must notify the supervisory authority "
        "[gdpr Article 33 paragraph 1]. It must also pay a fine."
    )

    result = verify_answer(
        answer,
        [CHUNK],
        judgement(
            claim(
                "The controller must notify the supervisory authority.",
                True,
                [CHUNK["chunk_id"]],
            ),
            claim("It must also pay a fine.", False, reason="No such rule found."),
        ),
    )

    assert result["status"] == "partially_verified"
    assert "The controller must notify" in result["answer"]
    assert "[gdpr Article 33 paragraph 1]" in result["answer"]
    assert "Not verified: It must also pay a fine." in result["answer"]
    assert result["claims"][1]["supported"] is False


def test_verify_answer_refuses_when_no_claim_is_supported():
    result = verify_answer(
        "The controller must pay a fine [gdpr Article 33 paragraph 1].",
        [CHUNK],
        judgement(
            claim(
                "The controller must pay a fine.",
                False,
                [CHUNK["chunk_id"]],
                "The paragraph does not mention a fine.",
            )
        ),
    )

    assert result["status"] == "unsupported"
    assert result["answer"].startswith("Insufficient evidence.")
    assert "gdpr Article 33 paragraph 1" in result["answer"]


def test_verify_answer_rejects_citation_not_present_in_retrieved_evidence():
    result = verify_answer(
        "The controller must notify the authority [gdpr Article 99 paragraph 1].",
        [CHUNK],
        judgement(
            claim(
                "The controller must notify the authority.",
                True,
                [CHUNK["chunk_id"]],
            )
        ),
    )

    assert result["status"] == "unsupported"
    assert result["citation_errors"] == [
        "Citation [gdpr Article 99 paragraph 1] is not in retrieved evidence."
    ]


@pytest.mark.parametrize(
    "judgement_response",
    [
        "not json",
        '{"claims":[]}',
        '{"claims":[{"claim_id":"claim_1","supported":"yes",'
        '"evidence_chunk_ids":[],"reason":""}]}',
    ],
)
def test_verify_answer_rejects_invalid_judge_output(judgement_response):
    with pytest.raises(VerificationError):
        verify_answer("A claim [gdpr Article 33 paragraph 1].", [CHUNK], judgement_response)


def test_verification_prompt_limits_claims_to_draft_and_cited_chunks():
    prompt = build_verification_prompt(
        "Who notifies the authority?",
        "The controller notifies the authority [gdpr Article 33 paragraph 1].",
        [CHUNK],
    )
    normalized_prompt = " ".join(prompt.split())

    assert "fixed claim segments" in normalized_prompt
    assert '"claim_id": "claim_1"' in normalized_prompt
    assert "minimum set of chunk IDs" in normalized_prompt
    assert '["gdpr-en-article-33-paragraph-1"]' in prompt


def test_verification_schema_restricts_judge_to_fixed_claim_ids():
    schema = verification_response_schema(
        "First statement. Second statement.",
        [CHUNK],
    )

    assert schema["properties"]["claims"]["items"]["properties"][
        "claim_id"
    ]["enum"] == ["claim_1", "claim_2"]
    assert schema["properties"]["claims"]["items"]["properties"][
        "evidence_chunk_ids"
    ]["items"]["enum"] == ["gdpr-en-article-33-paragraph-1"]


def test_verification_schema_ignores_standalone_citation_segments():
    schema = verification_response_schema(
        "The Act applies in the Union [ai_act Article 2 paragraph 1].\n"
        "[ai_act Article 2 paragraph 3]",
        [CHUNK],
    )

    assert schema["properties"]["claims"]["items"]["properties"][
        "claim_id"
    ]["enum"] == ["claim_1"]


def test_verify_answer_requires_a_verdict_for_each_fixed_claim():
    answer = (
        "The controller notifies the authority "
        "[gdpr Article 33 paragraph 1]. It must also pay a fine."
    )
    one_claim_only = {
        "claims": [
            {
                "claim_id": "claim_1",
                "supported": True,
                "evidence_chunk_ids": [CHUNK["chunk_id"]],
                "reason": "The evidence states this duty.",
            }
        ]
    }

    with pytest.raises(VerificationError, match="omitted claim IDs"):
        verify_answer(
            answer,
            [CHUNK],
            one_claim_only,
        )
