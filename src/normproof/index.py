import json
from functools import lru_cache

from normproof.config import ModelSettings, get_embedding_settings
from normproof.model_client import create_embedding

@lru_cache(maxsize=256)
def _embed_text_cached(text, provider, model, base_url):
    settings = ModelSettings(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=None,
    )
    return tuple(create_embedding(text, settings))


def embed_text(text, model=None):
    settings = get_embedding_settings()
    selected_model = model or settings.model
    if settings.provider == "ollama":
        return list(
            _embed_text_cached(
                text,
                settings.provider,
                selected_model,
                settings.base_url,
            )
        )
    return create_embedding(
        text,
        ModelSettings(
            provider=settings.provider,
            model=selected_model,
            base_url=settings.base_url,
            api_key=settings.api_key,
        ),
    )


def add_embedding(chunk, model=None):
    enriched_chunk = dict(chunk)
    enriched_chunk["embedding"] = embed_text(
        chunk["text"],
        model = model
    )
    return enriched_chunk

def build_index(input_file, output_file, model=None):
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