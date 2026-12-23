import json

from normproof.baseline import build_prompt
import normproof.baseline as baseline_module
import normproof.model_client as model_client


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
    assert "[gdpr Article 1 paragraph 1]" in prompt
    assert "Do not write the" in prompt


def test_generate_answer_sets_output_limit_and_returns_token_counts(monkeypatch):
    requests = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "response": "A grounded answer.",
                    "prompt_eval_count": 12,
                    "eval_count": 7,
                }
            ).encode("utf-8")

    def fake_urlopen(http_request, timeout):
        requests.append((http_request, timeout))
        return FakeResponse()

    monkeypatch.setattr(model_client.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("NORMPROOF_GENERATION_PROVIDER", "ollama")
    monkeypatch.setenv(
        "NORMPROOF_GENERATION_BASE_URL",
        "http://ollama-one:11434",
    )

    result = baseline_module.generate_answer(
        "Prompt",
        model="test-model",
        max_output_tokens=19,
    )

    payload = json.loads(requests[0][0].data.decode("utf-8"))
    assert payload["options"] == {"num_predict": 19}
    assert result["answer"] == "A grounded answer."
    assert result["prompt_tokens"] == 12
    assert result["completion_tokens"] == 7


def test_generate_answer_requests_json_format_when_requested(monkeypatch):
    requests = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "response": '{"action":"answer","arguments":{}}',
                    "prompt_eval_count": 12,
                    "eval_count": 7,
                }
            ).encode("utf-8")

    def fake_urlopen(http_request, timeout):
        requests.append(http_request)
        return FakeResponse()

    monkeypatch.setattr(model_client.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("NORMPROOF_GENERATION_PROVIDER", "ollama")
    monkeypatch.setenv(
        "NORMPROOF_GENERATION_BASE_URL",
        "http://ollama-one:11434",
    )

    schema = {
        "type": "object",
        "properties": {"action": {"type": "string"}},
    }
    baseline_module.generate_answer("Prompt", response_format=schema)

    payload = json.loads(requests[0].data.decode("utf-8"))
    assert payload["format"] == schema