import argparse
from pathlib import Path

from normproof.index import build_index


PROJECT_ROOT = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(
        description="Embed prepared NormProof chunks with the configured provider."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "chunks.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "index.jsonl",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override NORMPROOF_EMBEDDING_MODEL from .env.",
    )
    args = parser.parse_args()

    build_index(args.input, args.output, model=args.model)


if __name__ == "__main__":
    main()
