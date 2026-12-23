# NormProof

NormProof is a local, research-oriented agent that answers questions about the
EU Artificial Intelligence Act (AI Act) and the General Data Protection
Regulation (GDPR). It retrieves passages from the English and German legal
texts, can look up an article or follow a reference, and uses the retrieved
evidence to answer or abstain when it cannot support an answer.

> **Important:** This is a learning and evaluation prototype, not legal advice
> or a production compliance tool. Model answers and citations can be wrong;
> verify important conclusions against the official legal text.

## What it does

The evaluation runner sends each question through a bounded retrieval loop:

1. Search the local legal-text index for relevant passages.
2. Ask the language model whether to search again, fetch an article, follow a
   reference, or answer from the evidence collected so far.
3. Draft an answer and ask a structured model judge to check each claim against
   the retrieved text and citation.
4. Return the fully supported answer, only the supported claims with the
   remainder labelled unverified, or an insufficient-evidence response.

The repository includes a 60-question English/German evaluation set. Its
results are useful for development, but are not a guarantee of legal accuracy
or general performance.

## Requirements

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/)
- A local Ollama server or an OpenAI-compatible API

Copy `.env.example` to `.env` and configure each model provider. Shell
environment variables override values from `.env`. Generation and embedding
providers are configured independently; supported provider values are
`ollama` and `openai_compatible`.

The default configuration uses Ollama, with `llama3.2:3b` for generation and
`bge-m3` for embeddings. Pull those models before building the index or running
an evaluation:

```bash
ollama pull llama3.2:3b
ollama pull bge-m3
```

For an OpenAI-compatible hosted API, set the provider, model, base URL, and
API key in `.env`:

```dotenv
NORMPROOF_GENERATION_PROVIDER=openai_compatible
NORMPROOF_GENERATION_MODEL=your-chat-model
NORMPROOF_GENERATION_BASE_URL=https://api.openai.com/v1
NORMPROOF_GENERATION_API_KEY=your-api-key
```

Set the corresponding `NORMPROOF_EMBEDDING_*` values to use a hosted embedding
model. An OpenAI-compatible embeddings endpoint is required to build the local
index and run semantic retrieval. Provider-native Anthropic and Gemini APIs
are not supported by this client.

For Ollama running at a non-default address, set `OLLAMA_HOST` or the
provider-specific `NORMPROOF_GENERATION_BASE_URL` and
`NORMPROOF_EMBEDDING_BASE_URL`. When changing the embedding provider or model,
rebuild the index so document and query embeddings use the same model.

## Set up the project

```bash
git clone https://github.com/VishnuP2412/NormProof.git
cd NormProof
uv sync
cp .env.example .env
```

Edit `.env` for your model providers. Do not commit `.env` or put real API keys
in `.env.example`.

## Prepare legal-text data

The source HTML files and generated data are not stored in Git. Download the
four official consolidated texts listed in [`data/SOURCES.md`](data/SOURCES.md)
and save them under the listed filenames in `data/raw/`. Then build the chunks
and their embeddings:

```bash
uv run python build_chunks.py
uv run python build_index.py
```

The embedding build contacts Ollama and can take time. Rebuild the index when
you change the source texts or the chunking logic; it is not necessary to
rebuild it before every evaluation.

## Run the evaluation

```bash
uv run python eval/run_eval.py
```

By default, this runs all 60 cases using the providers and models from `.env`,
a four-step agent budget, and `top_k=5`. `--model` and `--embed-model` can
override the configured model names for a single run. Use `--help` to see
options for models, paths, output limits, and retrieval settings.

For a quick smoke test, run a small subset with a deliberately reduced step
budget. This checks the setup, but is **not** a substitute for the full
evaluation:

```bash
sed -n '1,4p' eval/cases.jsonl > /tmp/normproof-smoke-cases.jsonl
uv run python eval/run_eval.py \
  --cases /tmp/normproof-smoke-cases.jsonl \
  --allow-subset \
  --max-steps 2 \
  --output /tmp/normproof-smoke-results.jsonl \
  --trace /tmp/normproof-smoke-traces.jsonl
```

Results are written to `eval/results.jsonl`; execution traces are written to
`eval/traces.jsonl`. Both are local outputs and are ignored by Git. Traces
record evidence IDs, actions, token usage, and termination reasons without
storing the original question text or answer. Results include citation
precision/recall and a model-judged claim-support rate. That rate is an
evaluation signal, not independent proof of legal correctness: the same
generation model performs the verification. An invalid or unavailable judge
response is recorded as an error and never treated as a verified answer.
During a process, the parsed index and up
to 256 recent Ollama query embeddings are cached in memory. Hosted embedding
requests are not cached. Neither provider caches model-generated actions or
answers.

## Run the tests

```bash
uv run python -m pytest -q
```

## Project layout

- `src/normproof/agent.py` — bounded agent loop and tool selection
- `src/normproof/ingest.py` — legal article and paragraph parsing
- `src/normproof/config.py` — `.env` loading and independent provider settings
- `src/normproof/model_client.py` — Ollama and OpenAI-compatible model requests
- `src/normproof/index.py` — embeddings and index creation
- `src/normproof/retrieve.py` — semantic search and article/reference lookup
- `src/normproof/verify.py` — citation and model-judged claim verification
- `src/normproof/evaluate.py` — evaluation, result metrics, and source checks
- `eval/cases.jsonl` — bilingual evaluation questions and expected citations
- `data/SOURCES.md` — official legal-text sources and file checksums
