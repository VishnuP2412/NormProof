import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_OLLAMA_HOST = "http://172.22.144.1:11434"
DEFAULT_GENERATION_MODEL = "llama3.2:3b"
DEFAULT_EMBEDDING_MODEL = "bge-m3"
SUPPORTED_PROVIDERS = {"ollama", "openai_compatible"}


@dataclass(frozen=True)
class ModelSettings:
    provider: str
    model: str
    base_url: str
    api_key: str | None

    def __post_init__(self):
        if self.provider not in SUPPORTED_PROVIDERS:
            raise ValueError(f"Unsupported model provider: {self.provider!r}")
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if not self.base_url.strip():
            raise ValueError("base_url must not be empty")


def _settings_for(kind, default_model):
    provider = (
        os.environ.get(f"NORMPROOF_{kind}_PROVIDER", "").strip().lower()
        or "ollama"
    )
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported {kind.lower()} provider {provider!r}; expected "
            f"one of {', '.join(sorted(SUPPORTED_PROVIDERS))}"
        )

    model = os.environ.get(
        f"NORMPROOF_{kind}_MODEL",
        default_model,
    ).strip()
    if not model:
        raise ValueError(f"NORMPROOF_{kind}_MODEL must not be empty")

    if provider == "ollama":
        default_base_url = os.environ.get(
            "OLLAMA_HOST",
            DEFAULT_OLLAMA_HOST,
        )
    else:
        default_base_url = "https://api.openai.com/v1"
    base_url = (
        os.environ.get(f"NORMPROOF_{kind}_BASE_URL", "").strip()
        or default_base_url
    ).rstrip("/")
    if not base_url:
        raise ValueError(f"NORMPROOF_{kind}_BASE_URL must not be empty")
    if "://" not in base_url:
        base_url = f"http://{base_url}"
    parsed_base_url = urlsplit(base_url)
    if parsed_base_url.scheme not in {"http", "https"} or not parsed_base_url.netloc:
        raise ValueError(
            f"NORMPROOF_{kind}_BASE_URL must be an HTTP or HTTPS URL"
        )

    api_key = os.environ.get(f"NORMPROOF_{kind}_API_KEY")
    return ModelSettings(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key.strip() if api_key and api_key.strip() else None,
    )


def get_generation_settings():
    return _settings_for("GENERATION", DEFAULT_GENERATION_MODEL)


def get_embedding_settings():
    return _settings_for("EMBEDDING", DEFAULT_EMBEDDING_MODEL)
