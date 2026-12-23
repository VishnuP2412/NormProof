import json

import normproof.agent as agent_module
from normproof.agent import Agent


def make_agent(tmp_path, max_steps=3):
    return Agent(
        question="Who must notify the supervisory authority?",
        index_file=tmp_path / "index.jsonl",
        language="en",
        regulation="gdpr",
        max_steps=max_steps,
        trace_path=tmp_path / "traces.jsonl",
    )


def model_responses(monkeypatch, responses):
    remaining = iter(responses)
    calls = []

    def fake_generate(
        prompt,
        model,
        max_output_tokens=None,
        response_format=None,
    ):
        calls.append(
            {
                "prompt": prompt,
                "max_output_tokens": max_output_tokens,
                "response_format": response_format,
            }
        )
        response = next(remaining)
        if isinstance(response, dict):
            return {"model": model, **response}
        return {
            "answer": response,
            "model": model,
            "prompt_tokens": 2,
            "completion_tokens": 1,
        }

    monkeypatch.setattr(agent_module, "generate_answer", fake_generate)
    return calls


def supported_judgement(chunk_id, claim):
    return json.dumps(
        {
            "claims": [
                {
                    "claim_id": "claim_1",
                    "supported": True,
                    "evidence_chunk_ids": [chunk_id],
                    "reason": "The retrieved paragraph supports this claim.",
                }
            ]
        }
    )


def test_next_action_parses_valid_search_decision(tmp_path, monkeypatch):
    calls = model_responses(
        monkeypatch,
        ['{"action":"search","arguments":{"query":"breach notification"}}'],
    )
    agent = make_agent(tmp_path)

    decision = agent.next_action()

    assert decision == {
        "action": "search",
        "arguments": {"query": "breach notification"},
    }
    assert calls[0]["response_format"] == agent_module.ACTION_RESPONSE_SCHEMA


def test_action_schema_requires_arguments_for_each_action():
    branches = {
        branch["properties"]["action"]["const"]: branch
        for branch in agent_module.ACTION_RESPONSE_SCHEMA["oneOf"]
    }

    assert set(branches) == Agent.ALLOWED_ACTIONS
    assert branches["search"]["properties"]["arguments"]["required"] == [
        "query"
    ]
    assert branches["get_article"]["properties"]["arguments"]["required"] == [
        "article"
    ]
    assert branches["follow_reference"]["properties"]["arguments"]["required"] == [
        "source_chunk_id",
        "target_article_number",
    ]
    assert branches["answer"]["properties"]["arguments"]["additionalProperties"] is False


def test_action_parser_extracts_json_object_from_surrounding_text(tmp_path):
    agent = make_agent(tmp_path)

    decision = agent._parse_action(
        '```json\n{"action":"answer","arguments":{}}\n```'
    )

    assert decision == {"action": "answer", "arguments": {}}


def test_run_returns_error_for_invalid_model_json(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_module, "search", lambda **kwargs: [])
    model_responses(monkeypatch, ["not json"])
    agent = make_agent(tmp_path)

    result = agent.run()

    assert result["status"] == "error"
    assert "valid JSON" in result["termination_reason"]


def test_final_answer_prompt_requests_a_concise_direct_response(tmp_path):
    agent = make_agent(tmp_path)
    agent.retrieved_chunks["gdpr-en-article-33-paragraph-1"] = {
        "chunk_id": "gdpr-en-article-33-paragraph-1",
        "regulation": "gdpr",
        "language": "en",
        "article": "33",
        "paragraph": "1",
        "text": "The controller notifies the supervisory authority.",
    }

    assert "1-3 concise sentences" in agent.build_final_prompt()
    assert "Do not abstain when the retrieved text directly answers" in (
        agent.build_final_prompt()
    )
    budget_prompt = agent.build_final_prompt("maximum_tool_calls_reached")
    assert "do not include operational budget labels" in budget_prompt
    assert "Begin your answer with 'Max steps reached.'" not in budget_prompt


def test_run_searches_then_answers_with_citations(tmp_path, monkeypatch):
    chunk = {
        "chunk_id": "gdpr-en-article-33-paragraph-1",
        "regulation": "gdpr",
        "language": "en",
        "article": "33",
        "paragraph": "1",
        "text": "The controller notifies the supervisory authority.",
        "source_file": "gdpr.html",
        "embedding": [1.0, 0.0],
        "score": 0.9,
    }
    search_calls = []

    def fake_search(**kwargs):
        search_calls.append(kwargs)
        return [chunk]

    monkeypatch.setattr(agent_module, "search", fake_search)
    model_responses(
        monkeypatch,
        [
            '{"action":"answer","arguments":{}}',
            "The controller notifies the supervisory authority "
            "[gdpr Article 33 paragraph 1].",
            supported_judgement(
                "gdpr-en-article-33-paragraph-1",
                "The controller notifies the supervisory authority.",
            ),
        ],
    )
    agent = make_agent(tmp_path)

    result = agent.run()

    assert result["status"] == "answered"
    assert result["answer"] == (
        "The controller notifies the supervisory authority "
        "[gdpr Article 33 paragraph 1]."
    )
    assert result["verification"]["status"] == "verified"
    assert result["steps_performed"] == 1
    assert search_calls[0]["query"] == agent.question
    assert result["retrieved_chunk_ids"] == [
        "gdpr-en-article-33-paragraph-1"
    ]
    assert result["citations"] == [
        {
            "chunk_id": "gdpr-en-article-33-paragraph-1",
            "regulation": "gdpr",
            "article": "33",
            "paragraph": "1",
        }
    ]
    assert search_calls[0]["model"] == "bge-m3"


def test_run_returns_verified_statements_and_labels_unsupported_claims(
    tmp_path,
    monkeypatch,
):
    chunk = {
        "chunk_id": "gdpr-en-article-33-paragraph-1",
        "regulation": "gdpr",
        "language": "en",
        "article": "33",
        "paragraph": "1",
        "text": "The controller notifies the supervisory authority.",
    }
    monkeypatch.setattr(agent_module, "search", lambda **kwargs: [chunk])
    model_responses(
        monkeypatch,
        [
            '{"action":"answer","arguments":{}}',
            "The controller notifies the authority "
            "[gdpr Article 33 paragraph 1]. It must also pay a fine.",
            json.dumps(
                {
                    "claims": [
                        {
                            "claim_id": "claim_1",
                            "supported": True,
                            "evidence_chunk_ids": [chunk["chunk_id"]],
                            "reason": "The evidence identifies this duty.",
                        },
                        {
                            "claim_id": "claim_2",
                            "supported": False,
                            "evidence_chunk_ids": [],
                            "reason": "The evidence says nothing about a fine.",
                        },
                    ]
                }
            ),
        ],
    )
    agent = make_agent(tmp_path)

    result = agent.run()

    assert result["status"] == "partially_answered"
    assert result["verification"]["status"] == "partially_verified"
    assert "Verified statements:" in result["answer"]
    assert "Not verified: It must also pay a fine." in result["answer"]


def test_run_fails_closed_when_verifier_response_is_invalid(tmp_path, monkeypatch):
    chunk = {
        "chunk_id": "gdpr-en-article-33-paragraph-1",
        "regulation": "gdpr",
        "language": "en",
        "article": "33",
        "paragraph": "1",
        "text": "The controller notifies the supervisory authority.",
    }
    monkeypatch.setattr(agent_module, "search", lambda **kwargs: [chunk])
    calls = model_responses(
        monkeypatch,
        [
            '{"action":"answer","arguments":{}}',
            "The controller notifies the authority "
            "[gdpr Article 33 paragraph 1].",
            "not json",
        ],
    )
    agent = make_agent(tmp_path)

    result = agent.run()

    assert result["status"] == "error"
    assert result["answer"] is None
    assert result["verification"]["status"] == "error"
    assert "valid JSON" in result["verification"]["error"]
    assert calls[-1]["response_format"]["properties"]["claims"]["items"][
        "properties"
    ]["claim_id"]["enum"] == ["claim_1"]
    assert calls[-1]["response_format"]["properties"]["claims"]["items"][
        "properties"
    ]["evidence_chunk_ids"]["items"]["enum"] == [
        "gdpr-en-article-33-paragraph-1"
    ]


def test_run_dispatches_get_article_tool(tmp_path, monkeypatch):
    chunk = {
        "chunk_id": "gdpr-en-article-33-paragraph-1",
        "regulation": "gdpr",
        "language": "en",
        "article": "33",
        "paragraph": "1",
        "text": "Breach notification rule.",
        "source_file": "gdpr.html",
    }
    article_calls = []
    monkeypatch.setattr(agent_module, "search", lambda **kwargs: [])

    def fake_get_article(**kwargs):
        article_calls.append(kwargs)
        return [chunk]

    monkeypatch.setattr(agent_module, "get_article", fake_get_article)
    model_responses(
        monkeypatch,
        [
            '{"action":"get_article","arguments":{"article":"33"}}',
            '{"action":"answer","arguments":{}}',
            "The controller notifies the authority "
            "[gdpr Article 33 paragraph 1].",
            supported_judgement(
                "gdpr-en-article-33-paragraph-1",
                "The controller notifies the authority.",
            ),
        ],
    )
    agent = make_agent(tmp_path)

    result = agent.run()

    assert result["status"] == "answered"
    assert article_calls == [
        {
            "index_path": tmp_path / "index.jsonl",
            "article": "33",
            "language": "en",
            "regulation": "gdpr",
        }
    ]
    assert result["retrieved_chunk_ids"] == [
        "gdpr-en-article-33-paragraph-1"
    ]


def test_run_dispatches_follow_reference_tool(tmp_path, monkeypatch):
    chunk = {
        "chunk_id": "gdpr-en-article-34-paragraph-1",
        "regulation": "gdpr",
        "language": "en",
        "article": "34",
        "paragraph": "1",
        "text": "Communicate certain breaches to data subjects.",
        "source_file": "gdpr.html",
    }
    follow_calls = []
    monkeypatch.setattr(agent_module, "search", lambda **kwargs: [])

    def fake_follow_reference(**kwargs):
        follow_calls.append(kwargs)
        return {
            "source_chunk_id": "gdpr-en-article-33-paragraph-1",
            "target_article": "34",
            "retrieved_chunks": [chunk],
        }

    monkeypatch.setattr(agent_module, "follow_reference", fake_follow_reference)
    model_responses(
        monkeypatch,
        [
            '{"action":"follow_reference","arguments":'
            '{"source_chunk_id":"gdpr-en-article-33-paragraph-1",'
            '"target_article_number":"34"}}',
            '{"action":"answer","arguments":{}}',
            "The controller may also need to inform people "
            "[gdpr Article 34 paragraph 1].",
            supported_judgement(
                "gdpr-en-article-34-paragraph-1",
                "The controller may also need to inform people.",
            ),
        ],
    )
    agent = make_agent(tmp_path)

    result = agent.run()

    assert result["status"] == "answered"
    assert follow_calls == [
        {
            "index_path": tmp_path / "index.jsonl",
            "source_chunk_id": "gdpr-en-article-33-paragraph-1",
            "target_article_number": "34",
            "regulation": None,
            "language": None,
        }
    ]
    assert result["retrieved_chunk_ids"] == [
        "gdpr-en-article-34-paragraph-1"
    ]


def test_run_stops_at_tool_budget_and_answers_from_collected_evidence(
    tmp_path,
    monkeypatch,
):
    chunk = {
        "chunk_id": "gdpr-en-article-33-paragraph-1",
        "regulation": "gdpr",
        "language": "en",
        "article": "33",
        "paragraph": "1",
        "text": "The controller notifies the supervisory authority.",
        "source_file": "gdpr.html",
        "embedding": [1.0, 0.0],
        "score": 0.9,
    }
    search_calls = []

    def fake_search(**kwargs):
        search_calls.append(kwargs)
        return [chunk]

    monkeypatch.setattr(agent_module, "search", fake_search)
    model_calls = model_responses(
        monkeypatch,
        [
            "The controller must notify the supervisory authority "
            "[gdpr Article 33 paragraph 1].",
            supported_judgement(
                "gdpr-en-article-33-paragraph-1",
                "The controller must notify the supervisory authority.",
            ),
        ],
    )
    agent = make_agent(tmp_path, max_steps=1)

    result = agent.run()

    assert result["status"] == "step_budget_exceeded"
    assert "The controller must notify" in result["answer"]
    assert result["steps_performed"] == 1
    assert len(search_calls) == 1
    assert [call["max_output_tokens"] for call in model_calls] == [3584, 4095]
    assert result["retrieved_chunk_ids"] == [
        "gdpr-en-article-33-paragraph-1"
    ]


def test_run_reports_insufficient_evidence_if_answer_requested_without_chunks(
    tmp_path,
    monkeypatch,
):
    search_calls = []
    monkeypatch.setattr(
        agent_module,
        "search",
        lambda **kwargs: search_calls.append(kwargs) or [],
    )
    model_responses(monkeypatch, ['{"action":"answer","arguments":{}}'])
    agent = make_agent(tmp_path)

    result = agent.run()

    assert result["status"] == "insufficient_evidence"
    assert result["answer"].startswith("Insufficient evidence")
    assert "Searches performed:" in result["answer"]
    assert result["citations"] == []
    assert search_calls[0]["query"] == agent.question


def test_final_answer_abstention_is_reflected_in_run_status(tmp_path, monkeypatch):
    chunk = {
        "chunk_id": "gdpr-en-article-33-paragraph-1",
        "regulation": "gdpr",
        "language": "en",
        "article": "33",
        "paragraph": "1",
        "text": "Breach notification rule.",
    }
    monkeypatch.setattr(agent_module, "search", lambda **kwargs: [chunk])
    model_responses(
        monkeypatch,
        [
            '{"action":"answer","arguments":{}}',
            "The provided legal texts do not establish an answer.",
        ],
    )
    agent = make_agent(tmp_path)

    result = agent.run()

    assert result["status"] == "insufficient_evidence"
    assert result["termination_reason"] == "final_answer_abstained"
    assert "Evidence reviewed: gdpr Article 33 paragraph 1." in result["answer"]
    assert "Searches performed:" in result["answer"]


def test_action_parser_rejects_unknown_action(tmp_path):
    agent = make_agent(tmp_path)

    try:
        agent._parse_action(
            json.dumps({"action": "delete_index", "arguments": {}})
        )
    except ValueError as exc:
        assert "unknown agent action" in str(exc)
    else:
        raise AssertionError("Expected an unknown action to be rejected")


def test_empty_search_allows_one_different_retry_then_stops(
    tmp_path,
    monkeypatch,
):
    search_calls = []
    monkeypatch.setattr(
        agent_module,
        "search",
        lambda **kwargs: search_calls.append(kwargs) or [],
    )
    model_calls = model_responses(
        monkeypatch,
        [
            '{"action":"search","arguments":{"query":"different query"}}',
        ],
    )
    agent = make_agent(tmp_path)

    result = agent.run()

    assert result["status"] == "insufficient_evidence"
    assert result["termination_reason"] == (
        "repeated_retrieval_without_new_evidence"
    )
    assert result["steps_performed"] == 2
    assert len(search_calls) == 2
    assert len(model_calls) == 1
    assert search_calls[0]["query"] == agent.question


def test_duplicate_chunks_are_deduplicated_and_repeated_misses_stop(
    tmp_path,
    monkeypatch,
):
    chunk = {
        "chunk_id": "gdpr-en-article-33-paragraph-1",
        "regulation": "gdpr",
        "language": "en",
        "article": "33",
        "paragraph": "1",
        "text": "The controller notifies the supervisory authority.",
        "source_file": "gdpr.html",
    }
    search_calls = []

    def fake_search(**kwargs):
        search_calls.append(kwargs)
        return [chunk]

    monkeypatch.setattr(agent_module, "search", fake_search)
    model_responses(
        monkeypatch,
        [
            '{"action":"search","arguments":{"query":"second query"}}',
            '{"action":"search","arguments":{"query":"third query"}}',
            "Insufficient evidence. Some evidence was found.",
        ],
    )
    agent = make_agent(tmp_path)

    result = agent.run()

    assert result["status"] == "insufficient_evidence"
    assert result["steps_performed"] == 3
    assert len(search_calls) == 3
    assert result["retrieved_chunk_ids"] == [
        "gdpr-en-article-33-paragraph-1"
    ]
    assert "Insufficient evidence." in result["answer"]


def test_output_token_budget_is_enforced_and_traced(tmp_path, monkeypatch):
    chunk = {
        "chunk_id": "gdpr-en-article-33-paragraph-1",
        "regulation": "gdpr",
        "language": "en",
        "article": "33",
        "paragraph": "1",
        "text": "The controller notifies the supervisory authority.",
        "source_file": "gdpr.html",
    }
    monkeypatch.setattr(agent_module, "search", lambda **kwargs: [chunk])
    model_calls = []

    def fake_generate(
        prompt,
        model,
        max_output_tokens=None,
        response_format=None,
    ):
        model_calls.append(
            {"prompt": prompt, "max_output_tokens": max_output_tokens}
        )
        if len(model_calls) == 1:
            return {
                "answer": (
                    "The controller notifies the supervisory authority "
                    "[gdpr Article 33 paragraph 1]."
                ),
                "model": model,
                "prompt_tokens": 10,
                "completion_tokens": 44,
            }
        return {
            "answer": supported_judgement(
                "gdpr-en-article-33-paragraph-1",
                "The controller notifies the supervisory authority.",
            ),
            "model": model,
            "prompt_tokens": 20,
            "completion_tokens": 30,
        }

    monkeypatch.setattr(agent_module, "generate_answer", fake_generate)
    agent = Agent(
        question="Who must notify the supervisory authority?",
        index_file=tmp_path / "index.jsonl",
        language="en",
        regulation="gdpr",
        max_steps=3,
        max_output_tokens=300,
        final_answer_reserve=256,
        trace_path=tmp_path / "budget-trace.jsonl",
    )

    result = agent.run()

    assert result["status"] == "token_budget_exceeded"
    assert result["token_usage"] == {
        "prompt_tokens": 30,
        "completion_tokens": 74,
        "max_output_tokens": 300,
    }
    assert [call["max_output_tokens"] for call in model_calls] == [225, 256]


def test_trace_redacts_question_and_search_query(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_module, "search", lambda **kwargs: [])
    model_responses(
        monkeypatch,
        ['{"action":"search","arguments":{"query":"private search text"}}'],
    )
    agent = make_agent(tmp_path)

    result = agent.run()
    trace = json.loads((tmp_path / "traces.jsonl").read_text(encoding="utf-8"))

    assert result["status"] == "insufficient_evidence"
    assert "question_sha256" in trace
    assert "private search text" not in json.dumps(trace)
    assert "Who must notify" not in json.dumps(trace)
    assert trace["tool_history"][0]["arguments"]["query_sha256"]


def test_invalid_get_article_arguments_fall_back_to_search(tmp_path, monkeypatch):
    chunk = {
        "chunk_id": "ai_act-en-article-3-paragraph-1",
        "regulation": "ai_act",
        "language": "en",
        "article": "3",
        "paragraph": "1",
        "text": "AI system definition.",
    }
    search_calls = []
    monkeypatch.setattr(
        agent_module,
        "search",
        lambda **kwargs: search_calls.append(kwargs) or [chunk],
    )
    agent = make_agent(tmp_path)

    new_chunk_ids = agent._execute_action(
        {
            "action": "get_article",
            "arguments": {
                "article": "definition",
                "regulation": "EU AI Act",
            },
        }
    )

    assert new_chunk_ids == ["ai_act-en-article-3-paragraph-1"]
    assert search_calls[0]["regulation"] == "ai_act"
    assert "definition" in search_calls[0]["query"]
    assert [item["status"] for item in agent.tool_history] == [
        "fallback_to_search",
        "completed",
    ]


def test_search_with_both_regulations_removes_regulation_filter(
    tmp_path,
    monkeypatch,
):
    search_calls = []
    monkeypatch.setattr(
        agent_module,
        "search",
        lambda **kwargs: search_calls.append(kwargs) or [],
    )
    agent = make_agent(tmp_path)

    agent._execute_action(
        {
            "action": "search",
            "arguments": {
                "query": "training data governance",
                "regulation": "both",
            },
        }
    )

    assert search_calls[0]["regulation"] is None


def test_get_article_both_retrieves_each_regulation(tmp_path, monkeypatch):
    article_calls = []

    def fake_get_article(**kwargs):
        article_calls.append(kwargs)
        regulation = kwargs["regulation"]
        return [
            {
                "chunk_id": f"{regulation}-en-article-33-paragraph-1",
                "regulation": regulation,
                "language": "en",
                "article": "33",
                "paragraph": "1",
                "text": "Article text.",
            }
        ]

    monkeypatch.setattr(agent_module, "get_article", fake_get_article)
    agent = make_agent(tmp_path)

    new_chunk_ids = agent._execute_action(
        {
            "action": "get_article",
            "arguments": {"article": "33", "regulation": "both"},
        }
    )

    assert [call["regulation"] for call in article_calls] == ["ai_act", "gdpr"]
    assert len(new_chunk_ids) == 2


def test_follow_reference_converts_numeric_article_argument(tmp_path, monkeypatch):
    calls = []
    chunk = {
        "chunk_id": "gdpr-en-article-68-paragraph-1",
        "regulation": "gdpr",
        "language": "en",
        "article": "68",
        "paragraph": "1",
        "text": "Board composition.",
    }

    def fake_follow_reference(**kwargs):
        calls.append(kwargs)
        return {"retrieved_chunks": [chunk]}

    monkeypatch.setattr(agent_module, "follow_reference", fake_follow_reference)
    agent = make_agent(tmp_path)

    agent._execute_action(
        {
            "action": "follow_reference",
            "arguments": {
                "source_chunk_id": "gdpr-en-article-68-paragraph-3",
                "target_article_number": 68,
            },
        }
    )

    assert calls[0]["target_article_number"] == "68"
