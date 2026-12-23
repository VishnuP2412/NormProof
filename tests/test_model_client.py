import json

import pytest

from normproof.index import embed_text
import normproof.model_client as model_client
from normproof.config import ModelSettings, get_embedding_settings


class FakeResponse:
    def __init__(self, body):
        self.body = json.dumps(body).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


def test_openai_compatible_chat_request_uses_env_settings_and_auth(monkeypatch):
    requests = []

    def fake_urlopen(http_request, timeout):
        requests.append((http_request, timeout))
        return FakeResponse(
            {
                "choices": [
                    {"message": {"content": '{"action":"answer"}'}}
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 7},
            }
        )

    monkeypatch.setattr(model_client.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("NORMPROOF_GENERATION_PROVIDER", "openai_compatible")
    monkeypatch.setenv("NORMPROOF_GENERATION_MODEL", "hosted-chat")
    monkeypatch.setenv(
        "NORMPROOF_GENERATION_BASE_URL",
        "https://api.example.test/v1/",
    )
    monkeypatch.setenv("NORMPROOF_GENERATION_API_KEY", "test-token")

    from normproof.baseline import generate_answer

    schema = {
        "type": "object",
        "properties": {"action": {"const": "answer"}},
    }
    result = generate_answer(
        "Prompt",
        max_output_tokens=19,
        response_format=schema,
    )

    http_request, timeout = requests[0]
    payload = json.loads(http_request.data)
    assert http_request.full_url == (
        "https://api.example.test/v1/chat/completions"
    )
    assert http_request.get_header("Authorization") == "Bearer test-token"
    assert payload["model"] == "hosted-chat"
    assert payload["max_tokens"] == 19
    assert payload["response_format"] == {"type": "json_object"}
    assert timeout == 300
    assert result == {
        "answer": '{"action":"answer"}',
        "model": "hosted-chat",
        "prompt_tokens": 12,
        "completion_tokens": 7,
    }


def test_openai_compatible_embedding_request_returns_vector(monkeypatch):
    requests = []

    def fake_urlopen(http_request, timeout):
        requests.append(http_request)
        return FakeResponse(
            {"data": [{"embedding": [0.1, 0.2, 0.3]}]}
        )

    monkeypatch.setattr(model_client.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("NORMPROOF_EMBEDDING_PROVIDER", "openai_compatible")
    monkeypatch.setenv("NORMPROOF_EMBEDDING_MODEL", "hosted-embedding")
    monkeypatch.setenv(
        "NORMPROOF_EMBEDDING_BASE_URL",
        "https://api.example.test/v1",
    )
    monkeypatch.setenv("NORMPROOF_EMBEDDING_API_KEY", "embedding-token")

    vector = embed_text("test text")

    assert vector == [0.1, 0.2, 0.3]
    assert requests[0].full_url == (
        "https://api.example.test/v1/embeddings"
    )
    assert requests[0].get_header("Authorization") == (
        "Bearer embedding-token"
    )
    assert json.loads(requests[0].data) == {
        "model": "hosted-embedding",
        "input": "test text",
    }


def test_ollama_chat_request_keeps_local_protocol(monkeypatch):
    requests = []

    def fake_urlopen(http_request, timeout):
        requests.append(http_request)
        return FakeResponse(
            {
                "response": "Local answer.",
                "prompt_eval_count": 8,
                "eval_count": 4,
            }
        )

    monkeypatch.setattr(model_client.request, "urlopen", fake_urlopen)
    settings = ModelSettings(
        provider="ollama",
        model="local-model",
        base_url="http://localhost:11434",
        api_key=None,
    )

    result = model_client.generate_completion("Prompt", settings)

    assert requests[0].full_url == "http://localhost:11434/api/generate"
    assert json.loads(requests[0].data)["model"] == "local-model"
    assert result["answer"] == "Local answer."
    assert result["prompt_tokens"] == 8
    assert result["completion_tokens"] == 4


def test_embedding_settings_default_to_ollama_and_read_environment(monkeypatch):
    monkeypatch.setenv("NORMPROOF_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("NORMPROOF_EMBEDDING_MODEL", "custom-embed")
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")
    monkeypatch.delenv("NORMPROOF_EMBEDDING_BASE_URL", raising=False)

    settings = get_embedding_settings()

    assert settings.provider == "ollama"
    assert settings.model == "custom-embed"
    assert settings.base_url == "http://127.0.0.1:11434"


def test_unsupported_provider_fails_with_configuration_error(monkeypatch):
    monkeypatch.setenv("NORMPROOF_GENERATION_PROVIDER", "unsupported")

    from normproof.config import get_generation_settings

    with pytest.raises(ValueError, match="Unsupported generation provider"):
        get_generation_settings()
