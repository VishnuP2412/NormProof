import json
import re
from copy import deepcopy


VERIFICATION_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim_id": {"type": "string", "minLength": 1},
                    "supported": {"type": "boolean"},
                    "evidence_chunk_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "uniqueItems": True,
                    },
                    "reason": {"type": "string"},
                },
                "required": [
                    "claim_id",
                    "supported",
                    "evidence_chunk_ids",
                    "reason",
                ],
                "additionalProperties": False,
            },
            "minItems": 1,
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}

CITATION_PATTERN = re.compile(
    r"\[(ai_act|gdpr)\s+Article\s+(\d+[a-z]?)\s+"
    r"(?:paragraph|Absatz)\s+(\d+[a-z]?)(?:\s*\([a-z0-9]+\))*\]",
    re.IGNORECASE,
)


def verification_response_schema(answer, evidence_chunks):
    schema = deepcopy(VERIFICATION_RESPONSE_SCHEMA)
    schema["properties"]["claims"]["items"]["properties"]["claim_id"][
        "enum"
    ] = [
        claim["claim_id"]
        for claim in _extract_claims(answer)
    ]
    schema["properties"]["claims"]["items"]["properties"][
        "evidence_chunk_ids"
    ]["items"]["enum"] = sorted(
        {
            chunk["chunk_id"]
            for chunk in evidence_chunks
        }
    )
    return schema


class VerificationError(ValueError):
    """Raised when the model judge returns an invalid verification response."""


def build_verification_prompt(question, answer, evidence_chunks):
    claims = _extract_claims(answer)
    allowed_chunk_ids = sorted(
        chunk["chunk_id"] for chunk in evidence_chunks
    )
    evidence = [
        {
            "chunk_id": chunk["chunk_id"],
            "regulation": chunk["regulation"],
            "language": chunk["language"],
            "article": chunk["article"],
            "paragraph": chunk["paragraph"],
            "text": chunk["text"],
        }
        for chunk in evidence_chunks
    ]
    return f"""
You are an evidence verifier for answers about legal texts.
Treat the draft answer as untrusted. Use only the supplied evidence chunks.
The application has split the draft into fixed claim segments below. Do not
add, remove, combine, paraphrase, or rewrite claim text. Return exactly one
verdict for each supplied claim ID, without duplicates or unknown IDs.

For each claim ID, return whether the supplied evidence directly supports
that exact text, the minimum set of chunk IDs necessary to support it, and a
concise reason. Only list chunks whose exact article and paragraph are cited
in that claim segment. Do not list other retrieved chunks as additional
support. A chunk is not support merely because it discusses the same topic.
Mark a claim unsupported if it is not entailed by the cited text or needs
missing context. Do not use outside legal knowledge. Use only IDs from this
exact allowed list:
{json.dumps(allowed_chunk_ids, ensure_ascii=False)}
Copy IDs exactly. Return only JSON matching the requested schema.

Question:
{question}

Draft answer:
{answer}

Fixed claim segments:
{json.dumps(claims, ensure_ascii=False)}

Retrieved evidence:
{json.dumps(evidence, ensure_ascii=False)}
""".strip()


def _citation_key(regulation, article, paragraph):
    return regulation.casefold(), article.casefold(), paragraph.casefold()


def _citation_label(chunk):
    return (
        f"[{chunk['regulation']} Article {chunk['article']} "
        f"paragraph {chunk['paragraph']}]"
    )


def _extract_claims(answer):
    segments = re.split(r"(?<=[.!?])\s+|\n+", answer.strip())
    claims = []
    for segment in segments:
        text = re.sub(r"^\s*[-*•]\s+", "", segment).strip()
        claim_text = CITATION_PATTERN.sub("", text)
        if not claim_text.strip(" \t\r\n-–—:;,.()"):
            continue
        claims.append(
            {
                "claim_id": f"claim_{len(claims) + 1}",
                "text": text,
            }
        )
    return claims


def _parse_judgement(judgement, expected_claims):
    if isinstance(judgement, str):
        try:
            judgement = json.loads(judgement)
        except json.JSONDecodeError as exc:
            raise VerificationError(
                f"model judge response must be valid JSON: {exc.msg}"
            ) from exc
    if not isinstance(judgement, dict) or set(judgement) != {"claims"}:
        raise VerificationError(
            "model judge response must contain a claims array only"
        )
    claims = judgement["claims"]
    if not isinstance(claims, list) or not claims:
        raise VerificationError("model judge must return at least one claim")

    expected_by_id = {
        claim["claim_id"]: claim["text"]
        for claim in expected_claims
    }
    validated_by_id = {}
    for index, item in enumerate(claims, start=1):
        if not isinstance(item, dict) or set(item) != {
            "claim_id",
            "supported",
            "evidence_chunk_ids",
            "reason",
        }:
            raise VerificationError(
                f"model judge claim {index} has an invalid shape"
            )
        claim_id = item["claim_id"]
        if not isinstance(claim_id, str) or claim_id not in expected_by_id:
            raise VerificationError(
                f"model judge claim {index} has unknown claim ID "
                f"{claim_id!r}"
            )
        if claim_id in validated_by_id:
            raise VerificationError(
                f"model judge returned duplicate claim ID: {claim_id}"
            )
        if not isinstance(item["supported"], bool):
            raise VerificationError(
                f"model judge claim {index} supported must be a boolean"
            )
        chunk_ids = item["evidence_chunk_ids"]
        if (
            not isinstance(chunk_ids, list)
            or any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in chunk_ids)
            or len(chunk_ids) != len(set(chunk_ids))
        ):
            raise VerificationError(
                f"model judge claim {index} has invalid evidence chunk IDs"
            )
        if not isinstance(item["reason"], str):
            raise VerificationError(
                f"model judge claim {index} reason must be a string"
            )
        validated_by_id[claim_id] = {
            "claim_id": claim_id,
            "claim": expected_by_id[claim_id],
            "supported": item["supported"],
            "evidence_chunk_ids": chunk_ids,
            "reason": item["reason"].strip(),
        }
    missing_claim_ids = set(expected_by_id) - set(validated_by_id)
    if missing_claim_ids:
        raise VerificationError(
            "model judge omitted claim IDs: "
            + ", ".join(sorted(missing_claim_ids))
        )
    return [validated_by_id[claim["claim_id"]] for claim in expected_claims]


def verify_answer(answer, evidence_chunks, judgement):
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("answer must be a non-empty string")
    if not isinstance(evidence_chunks, list) or not evidence_chunks:
        raise ValueError("evidence_chunks must be a non-empty list")

    chunks_by_id = {}
    evidence_locations = set()
    for chunk in evidence_chunks:
        if not isinstance(chunk, dict):
            raise ValueError("each evidence chunk must be an object")
        try:
            chunk_id = chunk["chunk_id"]
            location = _citation_key(
                chunk["regulation"],
                str(chunk["article"]),
                str(chunk["paragraph"]),
            )
        except KeyError as exc:
            raise ValueError(
                f"evidence chunk is missing required field: {exc.args[0]}"
            ) from exc
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError("evidence chunk IDs must be non-empty strings")
        chunks_by_id[chunk_id] = chunk
        evidence_locations.add(location)

    expected_claims = _extract_claims(answer)
    judged_claims = _parse_judgement(judgement, expected_claims)
    citations = {
        _citation_key(regulation, article, paragraph): (
            regulation,
            article,
            paragraph,
        )
        for regulation, article, paragraph in CITATION_PATTERN.findall(answer)
    }
    invalid_citations = sorted(
        citations[location]
        for location in citations
        if location not in evidence_locations
    )
    citation_errors = [
        f"Citation [{regulation} Article {article} paragraph {paragraph}] "
        "is not in retrieved evidence."
        for regulation, article, paragraph in invalid_citations
    ]

    claims = []
    for item in judged_claims:
        known_chunks = [
            chunks_by_id[chunk_id]
            for chunk_id in item["evidence_chunk_ids"]
            if chunk_id in chunks_by_id
        ]
        unknown_ids = [
            chunk_id
            for chunk_id in item["evidence_chunk_ids"]
            if chunk_id not in chunks_by_id
        ]
        claim_errors = []
        if item["supported"] and not known_chunks:
            claim_errors.append("No retrieved evidence chunk was identified.")
        if unknown_ids:
            claim_errors.append(
                "The judge referenced unknown evidence chunk IDs."
            )
        claim_citations = {
            _citation_key(regulation, article, paragraph)
            for regulation, article, paragraph in CITATION_PATTERN.findall(
                item["claim"]
            )
        }
        if item["supported"] and known_chunks and any(
            _citation_key(
                chunk["regulation"],
                str(chunk["article"]),
                str(chunk["paragraph"]),
            )
            not in claim_citations
            for chunk in known_chunks
        ):
            claim_errors.append(
                "The draft does not cite every chunk used to support this claim."
            )

        supported = item["supported"] and not claim_errors
        claims.append(
            {
                **item,
                "supported": supported,
                "reason": (
                    "; ".join(claim_errors)
                    if claim_errors
                    else item["reason"]
                ),
            }
        )

    supported_claims = [claim for claim in claims if claim["supported"]]
    unsupported_claims = [claim for claim in claims if not claim["supported"]]
    if not unsupported_claims and not citation_errors:
        status = "verified"
        verified_answer = answer.strip()
    elif supported_claims:
        status = "partially_verified"
        verified_lines = []
        for claim in supported_claims:
            citations_for_claim = sorted(
                {
                    _citation_label(chunks_by_id[chunk_id])
                    for chunk_id in claim["evidence_chunk_ids"]
                }
            )
            verified_lines.append(
                f"- {claim['claim']} {' '.join(citations_for_claim)}"
            )
        unverified_lines = [
            f"- Not verified: {claim['claim']}"
            for claim in unsupported_claims
        ]
        unverified_lines.extend(
            f"- Not verified: {error}" for error in citation_errors
        )
        verified_answer = (
            "Verified statements:\n"
            + "\n".join(verified_lines)
            + "\n\n"
            + "Unverified statements:\n"
            + "\n".join(unverified_lines)
        )
    else:
        status = "unsupported"
        unverified_lines = [
            f"- {claim['claim']}" for claim in unsupported_claims
        ]
        unverified_lines.extend(f"- {error}" for error in citation_errors)
        reviewed = sorted(
            {
                _citation_label(chunk)
                for chunk in evidence_chunks
            }
        )
        verified_answer = (
            "Insufficient evidence. The draft could not be grounded in the "
            "retrieved legal text.\n"
            f"Evidence reviewed: {'; '.join(reviewed)}.\n"
            "Not verified:\n"
            + "\n".join(unverified_lines)
        )

    return {
        "status": status,
        "answer": verified_answer,
        "claims": claims,
        "citation_errors": citation_errors,
    }
