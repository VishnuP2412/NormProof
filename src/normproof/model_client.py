import json
from urllib import error, request

from normproof.config import ModelSettings


def _request_json(url, payload, settings, timeout, operation):
    headers = {"Content-Type": "application/json"}
    if settings.api_key:
        headers["Authorization"] = f"Bearer {settings.api_key}"
    http_request = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with request.urlopen(http_request, timeout=timeout) as response:
            response_body = response.read().decode("utf-8")
    except error.HTTPError as exc:
        raise RuntimeError(
            f"{settings.provider} {operation} request failed with HTTP "
            f"{exc.code}: {exc.reason}"
        ) from exc
    except error.URLError as exc:
        raise RuntimeError(
            f"Could not connect to {settings.provider} at "
            f"{settings.base_url}: {exc.reason}"
        ) from exc

    try:
        result = json.loads(response_body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"{settings.provider} returned invalid JSON for {operation}"
        ) from exc
    if not isinstance(result, dict):
        raise RuntimeError(
            f"{settings.provider} returned an invalid {operation} response"
        )
    return result


def _endpoint(base_url, path):
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


def _openai_response_format(response_format):
    if response_format == "json":
        return {"type": "json_object"}
    if isinstance(response_format, dict):
        return {"type": "json_object"}
    return None


def generate_completion(
    prompt,
    settings,
    model=None,
    max_output_tokens=None,
    response_format=None,
):
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt must be a non-empty string")
    if not isinstance(settings, ModelSettings):
        raise TypeError("settings must be ModelSettings")
    selected_model = model or settings.model
    if settings.provider == "ollama":
        payload = {
            "model": selected_model,
            "prompt": prompt,
            "stream": False,
        }
        if max_output_tokens is not None:
            payload["options"] = {"num_predict": max_output_tokens}
        if response_format is not None:
            payload["format"] = response_format
        result = _request_json(
            _endpoint(settings.base_url, "api/generate"),
            payload,
            settings,
            timeout=300,
            operation="generation",
        )
        answer = result.get("response")
        prompt_tokens = result.get("prompt_eval_count")
        completion_tokens = result.get("eval_count")
    else:
        payload = {
            "model": selected_model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        if max_output_tokens is not None:
            payload["max_tokens"] = max_output_tokens
        api_response_format = _openai_response_format(response_format)
        if api_response_format is not None:
            payload["response_format"] = api_response_format
        result = _request_json(
            _endpoint(settings.base_url, "chat/completions"),
            payload,
            settings,
            timeout=300,
            operation="generation",
        )
        try:
            answer = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "OpenAI-compatible API returned no assistant message"
            ) from exc
        usage = result.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")

    if not isinstance(answer, str) or not answer:
        raise RuntimeError(
            f"{settings.provider} returned no answer for model "
            f"{selected_model!r}"
        )
    return {
        "answer": answer,
        "model": selected_model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def create_embedding(text, settings, model=None):
    if not isinstance(text, str) or not text:
        raise ValueError("text must be a non-empty string")
    if not isinstance(settings, ModelSettings):
        raise TypeError("settings must be ModelSettings")
    selected_model = model or settings.model

    if settings.provider == "ollama":
        payload = {"model": selected_model, "input": text}
        result = _request_json(
            _endpoint(settings.base_url, "api/embed"),
            payload,
            settings,
            timeout=120,
            operation="embedding",
        )
        embeddings = result.get("embeddings")
        if (
            not isinstance(embeddings, list)
            or not embeddings
            or not isinstance(embeddings[0], list)
        ):
            raise RuntimeError(
                f"Ollama returned no embeddings for model {selected_model!r}"
            )
        vector = embeddings[0]
    else:
        payload = {
            "model": selected_model,
            "input": text,
        }
        result = _request_json(
            _endpoint(settings.base_url, "embeddings"),
            payload,
            settings,
            timeout=120,
            operation="embedding",
        )
        try:
            vector = result["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "OpenAI-compatible API returned no embedding vector"
            ) from exc

    if (
        not isinstance(vector, list)
        or not vector
        or any(
            not isinstance(value, (int, float)) or isinstance(value, bool)
            for value in vector
        )
    ):
        raise RuntimeError(
            f"{settings.provider} returned an invalid embedding vector"
        )
    return vector
