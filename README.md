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
3. Return an evidence-grounded answer, an insufficient-evidence response, or
   the evidence gathered when the step budget is reached.

The repository includes a 60-question English/German evaluation set. Its
results are useful for development, but are not a guarantee of legal accuracy
or general performance.

## Requirements

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running and reachable from the shell used to run
  the commands

The defaults are `llama3.2:3b` for generation and `bge-m3` for embeddings. Pull
them into Ollama before building the index or running an evaluation:

```bash
ollama pull llama3.2:3b
ollama pull bge-m3
```

Set `OLLAMA_HOST` if Ollama is not reachable at the address configured by the
project. For Ollama running on the same Linux environment, for example:

```bash
export OLLAMA_HOST=http://localhost:11434
```

If Ollama runs on another machine (including the Windows host when using WSL),
set this variable to that server's reachable address instead.

## Set up the project

```bash
git clone https://github.com/VishnuP2412/NormProof.git
cd NormProof
uv sync
```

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

By default, this runs all 60 cases with the `llama3.2:3b` generation model,
`bge-m3` embedding model, a four-step agent budget, and `top_k=5`. Use
`--help` to see options for models, paths, output limits, and retrieval settings.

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
storing the original question text. During a process, the parsed index and up
to 256 recent query embeddings are cached in memory. This reduces repeated
disk reads and duplicate embedding requests, but does not cache model-generated
actions or answers.

## Run the tests

```bash
uv run python -m pytest -q
```

## Project layout

- `src/normproof/agent.py` — bounded agent loop and tool selection
- `src/normproof/ingest.py` — legal article and paragraph parsing
- `src/normproof/index.py` — Ollama embeddings and index creation
- `src/normproof/retrieve.py` — semantic search and article/reference lookup
- `src/normproof/evaluate.py` — evaluation, result metrics, and source checks
- `eval/cases.jsonl` — bilingual evaluation questions and expected citations
- `data/SOURCES.md` — official legal-text sources and file checksums
