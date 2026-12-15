import argparse
from pathlib import Path

from normproof.index import build_index


PROJECT_ROOT = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(
        description="Embed the prepared NormProof chunks with Ollama."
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
    parser.add_argument("--model", default="bge-m3")
    args = parser.parse_args()

    build_index(args.input, args.output, model=args.model)


if __name__ == "__main__":
    main()
