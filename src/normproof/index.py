import json
import os
from functools import lru_cache
from urllib import error, request


@lru_cache(maxsize=256)
def _embed_text_cached(text, model, ollama_host):
    url = f"{ollama_host}/api/embed"

    payload = {
        "model": model,
        "input": text
    }

    body =  json.dumps(payload).encode("utf-8")

    http_request = request.Request(
        url,
        data = body,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )
    try:
        with request.urlopen(http_request,timeout=120) as response:
            response_body = response.read().decode("utf-8")

    except error.URLError as exc:
        raise RuntimeError(
            f"Could nont connnect to ollama at {ollama_host}: {exc}"
        ) from exc

    result = json.loads(response_body)

    embeddings = result.get("embeddings")

    if not embeddings:
        raise RuntimeError(
            f"Ollama returned no embeddings. Response: {result}"
        )

    return tuple(embeddings[0])


def embed_text(text, model="bge-m3"):
    ollama_host = os.environ.get(
        "OLLAMA_HOST",
        "http://172.22.144.1:11434"
    )
    return list(_embed_text_cached(text, model, ollama_host))


def add_embedding(chunk, model="bge-m3"):
    enriched_chunk = dict(chunk)
    enriched_chunk["embedding"] = embed_text(
        chunk["text"],
        model = model
    )
    return enriched_chunk

def build_index(input_file, output_file, model="bge-m3"):
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with input_file.open("r", encoding="utf-8") as source:
        chunks = [json.loads(line) for line in source if line.strip()]

    with output_file.open("w",encoding="utf-8",newline="\n") as destination:
        for number, chunk in enumerate(chunks, start = 1):
            enriched_chunk = add_embedding(
                chunk, model= model
            )

            destination.write(
                json.dumps(
                    enriched_chunk,
                    ensure_ascii=False,
                    sort_keys=True
                ) + "\n"
            )

            print(
                f"embedded {number}/{len(chunks)}",
                flush = True
            )