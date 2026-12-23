import json

import normproof.index as index_module
import normproof.model_client as model_client


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return b'{"embeddings":[[0.1,0.2]]}'


def test_embed_text_caches_by_text_model_and_host_and_returns_fresh_lists(
    monkeypatch,
):
    requests = []

    def fake_urlopen(http_request, timeout):
        requests.append(
            (
                http_request.full_url,
                timeout,
                json.loads(http_request.data),
            )
        )
        return FakeResponse()

    monkeypatch.setattr(model_client.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("OLLAMA_HOST", "http://ollama-one:11434")
    monkeypatch.setenv("NORMPROOF_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.delenv("NORMPROOF_EMBEDDING_BASE_URL", raising=False)

    first = index_module.embed_text("cache test query", model="model-one")
    first[0] = 9.0
    second = index_module.embed_text("cache test query", model="model-one")

    monkeypatch.setenv("OLLAMA_HOST", "http://ollama-two:11434")
    index_module.embed_text("cache test query", model="model-one")
    index_module.embed_text("cache test query", model="model-two")

    assert second == [0.1, 0.2]
    assert len(requests) == 3
    assert requests[0][0] == "http://ollama-one:11434/api/embed"
    assert requests[1][0] == "http://ollama-two:11434/api/embed"
    assert requests[2][2]["model"] == "model-two"
