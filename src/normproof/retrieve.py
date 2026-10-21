import json
import math
from pathlib import Path

from normproof.index import embed_text

def cosine_similarity(first_vector, second_vector):
    if len(first_vector) != len(second_vector):
        raise ValueError(
            "Cannot compare vectors with different dimensions"
        )

    first_length = math.sqrt(
        sum(value * value for value in first_vector)
    )

    second_length = math.sqrt(
        sum(value * value for value in second_vector)
    )

    if first_length == 0 or second_length == 0:
        raise ValueError(
            "Cannot compare a zero-length vector"
        )

    dot_product = sum(
        first_value * second_value 
        for first_value, second_value in zip(
            first_vector, 
            second_vector
        )
    )

    return dot_product / ( first_length * second_length)


def load_index(index_file):
    with index_file.open("r", encoding= "utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]

def search(query, index_file, top_k = 5, regulation = None, language = None):
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    records = load_index(index_file)

    if regulation is not None:
        records= [
            record for record in records if record["regulation"] == regulation
        ]

    if language is not None:
        records = [
            record for record in records if record["language"] == language
        ]

    if not records:
        return []

    query_vector = embed_text(query)

    scored_records = []

    for record in records:
        score = cosine_similarity(
            query_vector,
            record['embedding']
        )

        result = dict(record)
        result["score"] = score
        scored_records.append(result)

    scored_records.sort(
        key = lambda record: record["score"],
        reverse=True
    )

    return scored_records[:top_k]