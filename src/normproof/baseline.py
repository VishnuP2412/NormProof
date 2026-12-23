import time

from normproof.config import get_generation_settings
from normproof.model_client import generate_completion
from normproof.retrieve import search


def generate_answer(
    prompt,
    model=None,
    max_output_tokens=None,
    response_format=None,
):
    if max_output_tokens is not None and (
        not isinstance(max_output_tokens, int)
        or isinstance(max_output_tokens, bool)
        or max_output_tokens < 1
    ):
        raise ValueError("max_output_tokens must be a positive integer or None")
    if response_format is not None and not (
        response_format == "json" or isinstance(response_format, dict)
    ):
        raise ValueError("response_format must be None, 'json', or a JSON schema")

    if max_output_tokens is not None and (
        not isinstance(max_output_tokens, int)
        or isinstance(max_output_tokens, bool)
        or max_output_tokens < 1
    ):
        raise ValueError("max_output_tokens must be a positive integer or None")
    if response_format is not None and not (
        response_format == "json" or isinstance(response_format, dict)
    ):
        raise ValueError("response_format must be None, 'json', or a JSON schema")

    return generate_completion(
        prompt,
        settings=get_generation_settings(),
        model=model,
        max_output_tokens=max_output_tokens,
        response_format=response_format,
    )

def build_prompt(question, retrieved_chunks):
    evidence_sections = []
    allowed_citations = sorted(
        {
            (
                chunk["regulation"],
                str(chunk["article"]),
                str(chunk["paragraph"]),
            )
            for chunk in retrieved_chunks
        }
    )

    for number, chunk in enumerate(
        retrieved_chunks,
        start=1,
    ):
        evidence_sections.append(
            "\n".join(
                [
                    f"Evidence {number}",
                    f"Chunk ID: {chunk['chunk_id']}",
                    f"Regulation: {chunk['regulation']}",
                    f"Language: {chunk['language']}",
                    f"Article: {chunk['article']}",
                    f"Paragraph: {chunk['paragraph']}",
                    f"Text: {chunk['text']}",
                ]
            )
        )

    evidence = "\n\n".join(evidence_sections)
    citations = "\n".join(
        f"[{regulation} Article {article} paragraph {paragraph}]"
        for regulation, article, paragraph in allowed_citations
    )

    return f"""
    You answer questions using only the legal evidence below.
    
    If the evidence does not answer the question, say:
    "The provided legal texts do not establish an answer."
    
    Cite each legal claim using an exact citation from the allowed list below.
    Copy the regulation, article, and paragraph exactly. Do not write the
    placeholder "regulation" or cite "Evidence 1" as a citation.

    Allowed citations:
    {citations}
    
    Question:
    {question}
    
    Legal evidence:
    {evidence}
    
    Answer:
    """.strip()

def answer_question(
    question,
    index_file,
    top_k=5,
    regulation=None,
    language=None,
    model=None,
):
    started_at = time.perf_counter()

    retrieved_chunks = search(
        query=question,
        index_file=index_file,
        top_k=top_k,
        regulation=regulation,
        language=language,
    )

    if not retrieved_chunks:
        raise RuntimeError(
            "Retrieval returned no chunks for the question"
        )

    prompt = build_prompt(
        question,
        retrieved_chunks,
    )

    generation = generate_answer(
        prompt,
        model=model,
    )

    elapsed_seconds = time.perf_counter() - started_at

    citations = []

    for chunk in retrieved_chunks:
        citations.append(
            {
                "chunk_id": chunk["chunk_id"],
                "regulation": chunk["regulation"],
                "article": chunk["article"],
                "paragraph": chunk["paragraph"],
            }
        )

    return {
        "question": question,
        "answer": generation["answer"],
        "model": generation["model"],
        "citations": citations,
        "retrieved_chunk_ids": [
            chunk["chunk_id"]
            for chunk in retrieved_chunks
        ],
        "retrieval_scores": [
            chunk["score"]
            for chunk in retrieved_chunks
        ],
        "latency_seconds": elapsed_seconds,
    }