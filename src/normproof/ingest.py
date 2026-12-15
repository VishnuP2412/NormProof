from pathlib import Path
from bs4 import BeautifulSoup
import re, json


PARAGRAPH_LABEL = re.compile(r"^\(?\s*(\d+[a-z]?)\s*\.?\s*\)?$")
NUMBERED_LIST_LABEL = re.compile(
    r"^(?:\(\s*)?(\d+[a-z]?)(?:\s*[.)])?\s*\)?$"
)


def _direct_paragraph_label(element):
    label = element.find("span", class_="no-parag", recursive=False)
    if label is None:
        return None
    match = PARAGRAPH_LABEL.fullmatch(label.get_text(" ", strip=True))
    return match.group(1) if match else None


def _list_label(element):
    marker = element.select_one(".list.grid-list-column-1 span")
    if marker is None:
        return None
    match = NUMBERED_LIST_LABEL.fullmatch(
        marker.get_text(" ", strip=True).replace("\xa0", "").strip()
    )
    return match.group(1) if match else None


def _is_definitions_article(article_container):
    title = article_container.find("p", class_="stitle-article-norm")
    return (
        title is not None
        and re.search(r"definitions|begriff", title.get_text(" ", strip=True), re.I)
        is not None
    )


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

        match = re.search(r"(?:Article|Artikel)\s+(\d+[a-z]?)", heading_text, re.I)

        if match is None:
            continue

        article_number = match.group(1)

        article_container = heading.find_parent(
            "div",
            id=re.compile(r"^art_\d+[a-z]?$", re.I),
        )

        if article_container is None:
            continue

        paragraphs = []
        paragraph_numbers = []
        is_definitions_article = _is_definitions_article(article_container)
        has_numbered_body = any(
            _direct_paragraph_label(child) is not None
            or (
                is_definitions_article
                and _list_label(child) is not None
            )
            for child in article_container.find_all(
                ["div", "p"],
                recursive=False,
            )
        )

        for element in article_container.find_all(
            ["div", "p"],
            recursive=False,
        ):
            classes = element.get("class", [])
            if "norm" not in classes and not (
                element.name == "div"
                and "grid-container" in classes
                and "grid-list" in classes
            ):
                continue

            text = element.get_text(" ", strip=True)
            if not text:
                continue

            paragraph_number = _direct_paragraph_label(element)
            if paragraph_number is None and is_definitions_article:
                paragraph_number = _list_label(element)

            if paragraph_number is not None:
                paragraphs.append(text)
                paragraph_numbers.append(paragraph_number)
            elif (
                not paragraphs
                and has_numbered_body
                and is_definitions_article
            ):
                continue
            elif paragraphs:
                paragraphs[-1] += " " + text
            else:
                paragraphs.append(text)
                paragraph_numbers.append("1")

        records.append({
            "article_number": article_number,
            "title": heading_text,
            "paragraphs": paragraphs,
            "paragraph_numbers": paragraph_numbers,
        })

    return records

def split_paragraphs(articles, regulation, language, source_file):
    chunks = []
    for article in articles:
        article_number = article["article_number"]

        paragraph_numbers = article.get("paragraph_numbers")
        if paragraph_numbers is None:
            paragraph_numbers = [
                str(number)
                for number in range(1, len(article["paragraphs"]) + 1)
            ]
        if len(paragraph_numbers) != len(article["paragraphs"]):
            raise ValueError(
                "paragraph_numbers must contain one entry per paragraph"
            )

        for paragraph_number, text in zip(
            paragraph_numbers,
            article["paragraphs"],
        ):
            chunk_id = (
                f"{regulation}-{language}-"
                f"article-{article_number}-paragraph-{paragraph_number}"
            )

            chunk = {
                "chunk_id": chunk_id,
                "regulation": regulation,
                "language": language,
                "article": article_number,
                "paragraph": str(paragraph_number),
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