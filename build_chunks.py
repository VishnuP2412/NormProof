from pathlib import Path

from normproof.ingest import (
    parse_articles,
    split_paragraphs,
    write_chunks,
)


PROJECT_ROOT = Path(__file__).parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"


SOURCES = [
    {
        "path": RAW_DIR / "gdpr_consolidated_20260504_en.html",
        "regulation": "gdpr",
        "language": "en",
    },
    {
        "path": RAW_DIR / "gdpr_consolidated_20260504_de.html",
        "regulation": "gdpr",
        "language": "de",
    },
    {
        "path": RAW_DIR / "ai_act_consolidated_20260727_en.html",
        "regulation": "ai_act",
        "language": "en",
    },
    {
        "path": RAW_DIR / "ai_act_consolidated_20260727_de.html",
        "regulation": "ai_act",
        "language": "de",
    },
]


all_chunks = []

for source in SOURCES:
    articles = parse_articles(source["path"])

    chunks = split_paragraphs(
        articles,
        regulation=source["regulation"],
        language=source["language"],
        source_file=source["path"].name,
    )

    all_chunks.extend(chunks)

    print(
        source["path"].name,
        "articles=",
        len(articles),
        "chunks=",
        len(chunks),
    )

write_chunks(all_chunks, OUTPUT_FILE)

print("total chunks=", len(all_chunks))
print("wrote=", OUTPUT_FILE)