import json
from pathlib import Path

import pytest

import normproof.evaluate as evaluate_module
from normproof.evaluate import (
    citation_metrics,
    extract_citations,
    load_cases,
    run_evaluation,
    validate_index_file,
    validate_cases,
)
from normproof.ingest import parse_articles, split_paragraphs


ROOT = Path(__file__).resolve().parents[1]


def test_eval_dataset_has_expected_counts_twins_and_existing_citations():
    cases = load_cases(ROOT / "eval" / "cases.jsonl")
    validate_cases(cases)

    source_files = {
        ("ai_act", "en"): ROOT / "data" / "raw" / "ai_act_consolidated_20260727_en.html",
        ("ai_act", "de"): ROOT / "data" / "raw" / "ai_act_consolidated_20260727_de.html",
        ("gdpr", "en"): ROOT / "data" / "raw" / "gdpr_consolidated_20260504_en.html",
        ("gdpr", "de"): ROOT / "data" / "raw" / "gdpr_consolidated_20260504_de.html",
    }
    articles = {
        key: {
            article["article_number"]: article
            for article in parse_articles(source_file)
        }
        for key, source_file in source_files.items()
    }

    for case in cases:
        for citation in case["gold_citations"]:
            article = articles[
                (citation["regulation"], case["language"])
            ].get(citation["article"])
            assert article is not None
            assert citation["paragraph"] in article["paragraph_numbers"], (
                case["id"],
                citation,
            )
    for language in ("en", "de"):
        ai_articles = articles[("ai_act", language)]
        by_number = {
            article["article_number"]: dict(
                zip(article["paragraph_numbers"], article["paragraphs"])
            )
            for article in ai_articles.values()
        }
        assert (
            "military" in by_number["2"]["3"].lower()
            or "militär" in by_number["2"]["3"].lower()
        )
        assert (
            "ai system" in by_number["3"]["1"].lower()
            or "ki-system" in by_number["3"]["1"].lower()
        )
        assert (
            "annex iii" in by_number["6"]["2"].lower()
            or "anhang" in by_number["6"]["2"].lower()
        )

    for source_articles in articles.values():
        for article in source_articles.values():
            assert len(article["paragraph_numbers"]) == len(
                article["paragraphs"]
            )
            assert len(article["paragraph_numbers"]) == len(
                set(article["paragraph_numbers"])
            )


def test_validate_cases_rejects_broken_twin_reference():
    cases = [
        {
            "id": "q1",
            "question": "Question?",
            "language": "en",
            "type": "single_hop",
            "gold_citations": [],
            "reference_answer": "Answer.",
            "notes": "Test case.",
        },
        {
            "id": "q1_de",
            "question": "Frage?",
            "language": "de",
            "type": "single_hop",
            "gold_citations": [],
            "reference_answer": "Antwort.",
            "notes": "Test case.",
            "twin_of": "missing",
        },
    ]

    with pytest.raises(ValueError, match="English twin"):
        validate_cases(cases, require_full_set=False)


def test_extract_citations_and_metrics_use_exact_citation_locations():
    citations = extract_citations(
        "Supported by [gdpr Article 33 paragraph 1] and "
        "[ai_act Article 6 Absatz 2]."
    )

    assert citations == [
        {"regulation": "ai_act", "article": "6", "paragraph": "2"},
        {"regulation": "gdpr", "article": "33", "paragraph": "1"},
    ]
    metrics = citation_metrics(
        citations,
        [
            {"regulation": "gdpr", "article": "33", "paragraph": "1"},
            {"regulation": "gdpr", "article": "34", "paragraph": "1"},
        ],
    )
    assert metrics == {
        "true_positives": 1,
        "predicted_count": 2,
        "gold_count": 2,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
    }


def test_extract_citations_accepts_letter_suffixed_numbers():
    assert extract_citations("[ai_act Article 75A paragraph 1b]") == [
        {"regulation": "ai_act", "article": "75a", "paragraph": "1b"}
    ]


def test_extract_citations_resolves_evidence_and_placeholder_references():
    evidence = [
        {"regulation": "gdpr", "article": "37", "paragraph": "1"},
        {"regulation": "ai_act", "article": "27", "paragraph": "1"},
    ]

    citations = extract_citations(
        "Evidence 1 Article 37 paragraph 1(b) applies. "
        "[regulation Article 27 paragraph 1].",
        evidence,
    )

    assert citations == [
        {"regulation": "ai_act", "article": "27", "paragraph": "1"},
        {"regulation": "gdpr", "article": "37", "paragraph": "1"},
    ]


def test_index_validation_rejects_chunks_from_old_parser(tmp_path):
    source_dir = tmp_path / "raw"
    source_dir.mkdir()
    html = (
        '<div class="eli-subdivision" id="art_1">'
        '<p class="title-article-norm">Article 1</p>'
        '<div class="norm"><span class="no-parag">1.</span>'
        '<div class="norm inline-element"><p class="norm">Pinned text.</p>'
        "</div></div></div>"
    )
    chunks = []
    for (regulation, language), filename in evaluate_module.PINNED_SOURCE_FILES.items():
        source_file = source_dir / filename
        source_file.write_text(html, encoding="utf-8")
        chunks.extend(
            split_paragraphs(
                parse_articles(source_file),
                regulation=regulation,
                language=language,
                source_file=filename,
            )
        )

    index_file = tmp_path / "index.jsonl"
    index_file.write_text(
        "".join(
            json.dumps({**chunk, "embedding": [0.0]}) + "\n"
            for chunk in chunks
        ),
        encoding="utf-8",
    )
    validate_index_file(index_file, source_dir)

    stale_chunks = [dict(chunk) for chunk in chunks]
    stale_chunks[0]["text"] = "Outdated text."
    index_file.write_text(
        "".join(
            json.dumps({**chunk, "embedding": [0.0]}) + "\n"
            for chunk in stale_chunks
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Stale index chunk"):
        validate_index_file(index_file, source_dir)


def test_runner_writes_case_results_and_keeps_model_errors_visible(
    tmp_path,
    monkeypatch,
):
    cases_file = tmp_path / "cases.jsonl"
    results_file = tmp_path / "nested" / "results.jsonl"
    trace_file = tmp_path / "nested" / "traces.jsonl"
    citation = {"regulation": "gdpr", "article": "33", "paragraph": "1"}
    cases = [
        {
            "id": "q1",
            "question": "Who must report a breach?",
            "language": "en",
            "type": "single_hop",
            "gold_citations": [citation],
            "reference_answer": "The controller.",
            "notes": "Test.",
        },
        {
            "id": "q1_de",
            "question": "Wer muss eine Verletzung melden?",
            "language": "de",
            "type": "single_hop",
            "gold_citations": [citation],
            "reference_answer": "Der Verantwortliche.",
            "notes": "Test.",
            "twin_of": "q1",
        },
        {
            "id": "q2",
            "question": "Question outside the regulation?",
            "language": "en",
            "type": "unanswerable",
            "gold_citations": [],
            "reference_answer": "Insufficient evidence.",
            "notes": "Test.",
        },
    ]
    cases_file.write_text(
        "".join(json.dumps(case) + "\n" for case in cases),
        encoding="utf-8",
    )

    class FakeAgent:
        def __init__(self, question, **kwargs):
            self.question = question

        def run(self):
            if self.question.startswith("Question outside"):
                return {
                    "answer": "Insufficient evidence.",
                    "status": "error",
                    "termination_reason": "RuntimeError: model unavailable",
                    "steps_performed": 0,
                    "latency_seconds": 0.01,
                    "model": "fake",
                    "embed_model": "fake",
                    "token_usage": {},
                    "retrieved_chunk_ids": [],
                    "citations": [],
                    "tool_history": [],
                    "error": "RuntimeError: model unavailable",
                }
            return {
                "answer": "The controller [gdpr Article 33 paragraph 1].",
                "status": "answered",
                "termination_reason": "decision_maker_chose_answer",
                "steps_performed": 1,
                "latency_seconds": 0.02,
                "model": "fake",
                "embed_model": "fake",
                "token_usage": {"completion_tokens": 4},
                "retrieved_chunk_ids": ["gdpr-en-article-33-paragraph-1"],
                "citations": [citation],
                "tool_history": [],
            }

    monkeypatch.setattr(evaluate_module, "Agent", FakeAgent)

    records = run_evaluation(
        cases_file=cases_file,
        index_file=tmp_path / "index.jsonl",
        results_file=results_file,
        trace_file=trace_file,
        require_full_set=False,
        validate_index=False,
    )
    written = [
        json.loads(line)
        for line in results_file.read_text(encoding="utf-8").splitlines()
    ]

    assert len(records) == len(written) == 3
    assert written[0]["citation_metrics"]["precision"] == 1.0
    assert written[0]["citation_metrics"]["recall"] == 1.0
    assert written[0]["claim_support_metrics"] is None
    assert written[2]["status"] == "error"
    assert written[2]["error"] == "RuntimeError: model unavailable"


def test_evaluation_record_reports_model_judged_claim_support():
    case = {
        "id": "q1",
        "question": "Question?",
        "language": "en",
        "type": "single_hop",
        "gold_citations": [],
        "reference_answer": "Reference answer.",
    }

    record = evaluate_module._evaluation_record(
        case,
        {
            "answer": "Partly supported.",
            "status": "partially_answered",
            "citations": [],
            "verification": {
                "status": "partially_verified",
                "claims": [
                    {"claim": "Supported claim.", "supported": True},
                    {"claim": "Unsupported claim.", "supported": False},
                ],
            },
        },
    )

    assert record["claim_support_metrics"] == {
        "evaluator": "model_judge",
        "supported_claims": 1,
        "claim_count": 2,
        "support_rate": 0.5,
    }


def test_runner_rejects_output_path_that_would_overwrite_inputs(tmp_path):
    cases_file = tmp_path / "cases.jsonl"
    original_content = json.dumps(
        {
            "id": "q1",
            "question": "Question?",
            "language": "en",
            "type": "single_hop",
            "gold_citations": [],
            "reference_answer": "Answer.",
            "notes": "Test.",
        }
    ) + "\n"
    cases_file.write_text(original_content, encoding="utf-8")

    with pytest.raises(ValueError, match="must be different"):
        run_evaluation(
            cases_file=cases_file,
            index_file=tmp_path / "index.jsonl",
            results_file=cases_file,
            trace_file=None,
            require_full_set=False,
            validate_index=False,
        )

    assert cases_file.read_text(encoding="utf-8") == original_content
