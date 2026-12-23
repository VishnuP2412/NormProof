import json
import re
from collections import Counter
from pathlib import Path

from normproof.agent import Agent
from normproof.ingest import parse_articles, split_paragraphs


CASE_TYPES = {"single_hop", "multi_hop", "unanswerable"}
REGULATIONS = {"ai_act", "gdpr"}
EXPECTED_COUNTS = {
    ("en", "single_hop"): 15,
    ("en", "multi_hop"): 10,
    ("en", "unanswerable"): 5,
    ("de", "single_hop"): 15,
    ("de", "multi_hop"): 10,
    ("de", "unanswerable"): 5,
}
CITATION_PATTERN = re.compile(
    r"\[(ai_act|gdpr)\s+Article\s+(\d+[a-z]?)\s+"
    r"(?:paragraph|Absatz)\s+(\d+[a-z]?)(?:\s*\([a-z0-9]+\))*\]",
    re.IGNORECASE,
)
GENERIC_CITATION_PATTERN = re.compile(
    r"\[(?:regulation|the regulation|EU AI Act|AI Act)\s+Article\s+"
    r"(\d+[a-z]?)\s+(?:paragraph|Absatz)\s+"
    r"(\d+[a-z]?)(?:\s*\([a-z0-9]+\))*\]",
    re.IGNORECASE,
)
EVIDENCE_REFERENCE_PATTERN = re.compile(r"\bEvidence\s+(\d+)\b", re.IGNORECASE)
ARTICLE_PARAGRAPH_REFERENCE_PATTERN = re.compile(
    r"\bArticle\s+(\d+[a-z]?)\s+(?:paragraph|Absatz)\s+"
    r"(\d+[a-z]?)(?:\s*\([a-z0-9]+\))*",
    re.IGNORECASE,
)
PARENTHETICAL_PARAGRAPH_REFERENCE_PATTERN = re.compile(
    r"\bArticle\s+(\d+[a-z]?)\s*\(\s*(\d+[a-z]?)\s*\)",
    re.IGNORECASE,
)
PINNED_SOURCE_FILES = {
    ("ai_act", "en"): "ai_act_consolidated_20260727_en.html",
    ("ai_act", "de"): "ai_act_consolidated_20260727_de.html",
    ("gdpr", "en"): "gdpr_consolidated_20260504_en.html",
    ("gdpr", "de"): "gdpr_consolidated_20260504_de.html",
}
DEFAULT_SOURCE_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def load_cases(cases_file):
    if not isinstance(cases_file, Path):
        raise TypeError("cases_file must be a pathlib.Path")

    cases = []
    for line_number, line in enumerate(
        cases_file.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in {cases_file} at line {line_number}"
            ) from exc
    return cases


def _citation_key(citation):
    return (
        citation["regulation"],
        str(citation["article"]).lower(),
        str(citation["paragraph"]).lower(),
    )


def validate_cases(cases, require_full_set=True):
    if not isinstance(cases, list) or not cases:
        raise ValueError("evaluation cases must be a non-empty list")

    by_id = {}
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("each evaluation case must be an object")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("each evaluation case must have a non-empty id")
        if case_id in by_id:
            raise ValueError(f"duplicate evaluation case id: {case_id}")
        by_id[case_id] = case

        for field in ("question", "reference_answer", "notes"):
            if not isinstance(case.get(field), str) or not case[field].strip():
                raise ValueError(f"{case_id}: {field} must be a non-empty string")
        if case.get("language") not in {"en", "de"}:
            raise ValueError(f"{case_id}: language must be 'en' or 'de'")
        if case.get("type") not in CASE_TYPES:
            raise ValueError(f"{case_id}: unsupported case type")

        citations = case.get("gold_citations")
        if not isinstance(citations, list):
            raise ValueError(f"{case_id}: gold_citations must be a list")
        citation_keys = []
        for citation in citations:
            if not isinstance(citation, dict):
                raise ValueError(f"{case_id}: each citation must be an object")
            regulation = citation.get("regulation")
            article = citation.get("article")
            paragraph = citation.get("paragraph")
            if regulation not in REGULATIONS:
                raise ValueError(f"{case_id}: invalid citation regulation")
            if (
                re.fullmatch(r"\d+[a-z]?", str(article), re.I) is None
                or re.fullmatch(r"\d+[a-z]?", str(paragraph), re.I) is None
            ):
                raise ValueError(
                    f"{case_id}: article and paragraph citations must be "
                    "numbers with optional letter suffixes"
                )
            citation_keys.append(_citation_key(citation))
        if len(citation_keys) != len(set(citation_keys)):
            raise ValueError(f"{case_id}: duplicate gold citation")

    german_twins = Counter()
    for case in cases:
        twin_id = case.get("twin_of")
        if case["language"] == "en":
            if twin_id is not None:
                raise ValueError(f"{case['id']}: English base case cannot have twin_of")
            continue
        if not isinstance(twin_id, str) or twin_id not in by_id:
            raise ValueError(f"{case['id']}: German case must reference an English twin")
        twin = by_id[twin_id]
        if twin["language"] != "en":
            raise ValueError(f"{case['id']}: twin_of must reference an English case")
        if case["type"] != twin["type"]:
            raise ValueError(f"{case['id']}: twin type differs from {twin_id}")
        if {
            _citation_key(citation) for citation in case["gold_citations"]
        } != {
            _citation_key(citation) for citation in twin["gold_citations"]
        }:
            raise ValueError(f"{case['id']}: twin citations differ from {twin_id}")
        german_twins[twin_id] += 1

    if any(count != 1 for count in german_twins.values()):
        raise ValueError("each English case may have only one German twin")
    if require_full_set:
        if len(cases) != sum(EXPECTED_COUNTS.values()):
            raise ValueError("the complete evaluation set must contain 60 cases")
        counts = Counter((case["language"], case["type"]) for case in cases)
        if dict(counts) != EXPECTED_COUNTS:
            raise ValueError("evaluation case counts do not match the M2 distribution")
        if len(german_twins) != 30 or len(german_twins) != sum(
            case["language"] == "en" for case in cases
        ):
            raise ValueError("each English base case must have one German twin")


def extract_citations(answer, evidence_citations=()):
    if not isinstance(answer, str):
        return []
    citations = {
        (regulation.lower(), article.lower(), paragraph.lower())
        for regulation, article, paragraph in CITATION_PATTERN.findall(answer)
    }
    evidence_locations = {
        _citation_key(citation)
        for citation in evidence_citations
        if isinstance(citation, dict)
        and citation.get("regulation") in REGULATIONS
        and re.fullmatch(r"\d+[a-z]?", str(citation.get("article")), re.I)
        and re.fullmatch(r"\d+[a-z]?", str(citation.get("paragraph")), re.I)
    }

    for match in EVIDENCE_REFERENCE_PATTERN.finditer(answer):
        evidence_index = int(match.group(1)) - 1
        if 0 <= evidence_index < len(evidence_citations):
            citation = evidence_citations[evidence_index]
            if isinstance(citation, dict) and citation.get("regulation") in REGULATIONS:
                citations.add(_citation_key(citation))

    location_patterns = (
        GENERIC_CITATION_PATTERN,
        ARTICLE_PARAGRAPH_REFERENCE_PATTERN,
        PARENTHETICAL_PARAGRAPH_REFERENCE_PATTERN,
    )
    for pattern in location_patterns:
        for article, paragraph in pattern.findall(answer):
            matching_citations = {
                citation
                for citation in evidence_locations
                if citation[1] == article.lower()
                and citation[2] == paragraph.lower()
            }
            if len(matching_citations) == 1:
                citations.update(matching_citations)

    return [
        {
            "regulation": regulation,
            "article": article,
            "paragraph": paragraph,
        }
        for regulation, article, paragraph in sorted(citations)
    ]


def citation_metrics(predicted_citations, gold_citations):
    predicted = {_citation_key(citation) for citation in predicted_citations}
    gold = {_citation_key(citation) for citation in gold_citations}
    correct = len(predicted & gold)
    precision = (
        correct / len(predicted)
        if predicted
        else (1.0 if not gold else 0.0)
    )
    recall = correct / len(gold) if gold else None
    if recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "true_positives": correct,
        "predicted_count": len(predicted),
        "gold_count": len(gold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def validate_index_file(index_file, source_dir=DEFAULT_SOURCE_DIR):
    if not isinstance(index_file, Path):
        raise TypeError("index_file must be a pathlib.Path")
    if not isinstance(source_dir, Path):
        raise TypeError("source_dir must be a pathlib.Path")

    expected_chunks = {}
    for (regulation, language), filename in PINNED_SOURCE_FILES.items():
        source_file = source_dir / filename
        articles = parse_articles(source_file)
        chunks = split_paragraphs(
            articles,
            regulation=regulation,
            language=language,
            source_file=filename,
        )
        for chunk in chunks:
            expected_chunks[chunk["chunk_id"]] = chunk

    seen = set()
    with index_file.open("r", encoding="utf-8") as index:
        for line_number, line in enumerate(index, start=1):
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {index_file} at line {line_number}"
                ) from exc
            chunk_id = chunk.get("chunk_id") if isinstance(chunk, dict) else None
            if chunk_id not in expected_chunks:
                raise ValueError(
                    f"Unexpected chunk {chunk_id!r} in {index_file}; "
                    "rebuild the index from the current pinned sources"
                )
            if chunk_id in seen:
                raise ValueError(f"Duplicate chunk id {chunk_id!r} in {index_file}")
            expected = expected_chunks[chunk_id]
            for field in (
                "regulation",
                "language",
                "article",
                "paragraph",
                "source_file",
                "text",
            ):
                if chunk.get(field) != expected[field]:
                    raise ValueError(
                        f"Stale index chunk {chunk_id!r}: {field} does not match "
                        "the current pinned source; rebuild chunks and index"
                    )
            seen.add(chunk_id)

    missing = set(expected_chunks) - seen
    if missing:
        first_missing = min(missing)
        raise ValueError(
            f"Index is missing {len(missing)} source chunks, including "
            f"{first_missing!r}; rebuild chunks and index"
        )


def _evaluation_record(case, result):
    answer_citations = extract_citations(
        result.get("answer"),
        result.get("citations", []),
    )
    expected_refusal = case["type"] == "unanswerable"
    refusal_correct = (
        result.get("status") == "insufficient_evidence"
        if expected_refusal
        else None
    )
    over_refusal = (
        result.get("status") == "insufficient_evidence"
        if not expected_refusal
        else None
    )
    verification = result.get("verification")
    verified_claims = (
        verification.get("claims", [])
        if isinstance(verification, dict)
        else []
    )
    claim_support_metrics = None
    if verified_claims:
        supported_count = sum(
            claim.get("supported") is True
            for claim in verified_claims
            if isinstance(claim, dict)
        )
        claim_count = len(verified_claims)
        claim_support_metrics = {
            "evaluator": "model_judge",
            "supported_claims": supported_count,
            "claim_count": claim_count,
            "support_rate": supported_count / claim_count,
        }
    return {
        "case_id": case["id"],
        "language": case["language"],
        "type": case["type"],
        "question": case["question"],
        "reference_answer": case["reference_answer"],
        "gold_citations": case["gold_citations"],
        "answer": result.get("answer"),
        "status": result.get("status"),
        "termination_reason": result.get("termination_reason"),
        "steps_performed": result.get("steps_performed"),
        "latency_seconds": result.get("latency_seconds"),
        "model": result.get("model"),
        "embed_model": result.get("embed_model"),
        "generation_provider": result.get("generation_provider"),
        "embedding_provider": result.get("embedding_provider"),
        "token_usage": result.get("token_usage"),
        "retrieved_chunk_ids": result.get("retrieved_chunk_ids", []),
        "evidence_citations": result.get("citations", []),
        "tool_history": result.get("tool_history", []),
        "answer_citations": answer_citations,
        "citation_metrics": citation_metrics(
            answer_citations,
            case["gold_citations"],
        ),
        "refusal_expected": expected_refusal,
        "refusal_correct": refusal_correct,
        "over_refusal": over_refusal,
        "verification": verification,
        "claim_support_metrics": claim_support_metrics,
        "error": result.get("error"),
    }


def run_evaluation(
    cases_file,
    index_file,
    results_file,
    trace_file=Path("eval/results/agent_traces.jsonl"),
    model=None,
    embed_model=None,
    max_steps=4,
    max_output_tokens=4096,
    top_k=5,
    require_full_set=True,
    validate_index=True,
):
    for name, value in (
        ("cases_file", cases_file),
        ("index_file", index_file),
        ("results_file", results_file),
    ):
        if not isinstance(value, Path):
            raise TypeError(f"{name} must be a pathlib.Path")
    if trace_file is not None and not isinstance(trace_file, Path):
        raise TypeError("trace_file must be a pathlib.Path or None")
    for name, value in (
        ("max_steps", max_steps),
        ("max_output_tokens", max_output_tokens),
        ("top_k", top_k),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    cases = load_cases(cases_file)
    validate_cases(cases, require_full_set=require_full_set)
    resolved_paths = {
        "cases_file": cases_file.resolve(),
        "index_file": index_file.resolve(),
        "results_file": results_file.resolve(),
    }
    if trace_file is not None:
        resolved_paths["trace_file"] = trace_file.resolve()
    if len(set(resolved_paths.values())) != len(resolved_paths):
        raise ValueError("cases, index, results and trace files must be different")
    if validate_index:
        validate_index_file(index_file)

    results_file.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with results_file.open("w", encoding="utf-8", newline="\n") as output:
        for case in cases:
            agent = Agent(
                question=case["question"],
                index_file=index_file,
                language=case["language"],
                top_k=top_k,
                max_steps=max_steps,
                model=model,
                embed_model=embed_model,
                max_output_tokens=max_output_tokens,
                trace_path=trace_file,
            )
            record = _evaluation_record(case, agent.run())
            output.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            )
            output.flush()
            records.append(record)
    return records