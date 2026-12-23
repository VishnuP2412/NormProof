import argparse
import json
import sys
from collections import Counter
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from normproof.evaluate import run_evaluation


def main():
    parser = argparse.ArgumentParser(
        description="Run the NormProof agent against the bilingual evaluation set."
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=REPOSITORY_ROOT / "eval" / "cases.jsonl",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "processed" / "index.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "eval" / "results.jsonl",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=REPOSITORY_ROOT / "eval" / "traces.jsonl",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override NORMPROOF_GENERATION_MODEL from .env.",
    )
    parser.add_argument(
        "--embed-model",
        default=None,
        help="Override NORMPROOF_EMBEDDING_MODEL from .env.",
    )
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--allow-subset",
        action="store_true",
        help="Allow a structurally valid subset instead of requiring all 60 cases.",
    )
    args = parser.parse_args()

    records = run_evaluation(
        cases_file=args.cases,
        index_file=args.index,
        results_file=args.output,
        trace_file=args.trace,
        model=args.model,
        embed_model=args.embed_model,
        max_steps=args.max_steps,
        max_output_tokens=args.max_output_tokens,
        top_k=args.top_k,
        require_full_set=not args.allow_subset,
    )
    print(
        json.dumps(
            {
                "cases": len(records),
                "statuses": dict(Counter(record["status"] for record in records)),
                "results_file": str(args.output),
                "trace_file": str(args.trace),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()