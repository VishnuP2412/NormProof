from pathlib import Path
from bs4 import BeautifulSoup
import re, json

def parse_articles(file_path):
    if not isinstance(file_path,Path):
        raise TypeError(
            f"Ingestion requires a pathlib.Path, got {type(file_path).__name__}"
            f"Wrap it with Path(...) at the call site."
            )

    html_text = file_path.read_text(encoding='utf-8')
    soup = BeautifulSoup(html_text, "html.parser")

    article_headings = soup.select("p.title-article-norm")
    records = []

    for heading in article_headings:
        heading_text = heading.get_text(" ", strip=True)

        match =  re.search(r"(?:Article|Artikel)\s+(\d+)", heading_text)

        if match is None:
            continue

        article_number = match.group(1)

        article_container = heading.find_parent(
            "div",
            id=re.compile(r"^art_\d+$"),
        )

        if article_container is None:
            continue

        paragraphs = []

        for paragraph in article_container.find_all(["div", "p"], class_="norm", recursive=False,):
            text = paragraph.get_text(" ",strip=True)

            if text:
                paragraphs.append(text)

        records.append({
            "article_number": article_number,
            "title": heading_text,
            "paragraphs": paragraphs,
        })

    return records

def split_paragraphs(articles, regulation, language, source_file):
    chunks = []
    for article in articles:
        article_number = article["article_number"]

        for paragraph_index, text in enumerate(article["paragraphs"], start=1):
            chunk_id = (
                f"{regulation}-{language}-"
                f"article-{article_number}-"
                f"paragraph-{paragraph_index}"
            )

            chunk = {
                "chunk_id": chunk_id,
                "regulation": regulation,
                "language": language,
                "article": article_number,
                "paragraph": str(paragraph_index),
                "text": text,
                "source_file": source_file,
            }

            chunks.append(chunk)

    return chunks


def write_chunks(chunks, output_file):
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8", newline="\n") as file:
        for chunk in chunks:
            line = json.dumps(chunk, ensure_ascii=False, sort_keys=True)

            file.write(line + "\n")