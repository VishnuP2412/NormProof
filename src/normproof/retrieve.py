import json
import math
import re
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

def get_article(index_path, article, language, regulation):
    # Path Validation
    if not isinstance(index_path, Path):
        if isinstance(index_path, str):
            raise TypeError(f"Enter path: '{index_path}' as string. Encapsulate path with Path() before calling function")
        raise TypeError(f"Invaid File Path ('{index_path})")

    # Regulation validation
    if not isinstance(regulation, str):
        raise TypeError(f"Invalid parameter type: {type(regulation).__name__}. Need a string type")

    # Language Validation
    if not isinstance(language, str):
        raise TypeError(f"Invalid parameter type: {type(language).__name__}. Need a string type")

    # Article Validation
    if not isinstance(article, str):
        raise TypeError(f"Invalid parameter type: {type(article).__name__}. Need a string type")

    regulation, language = regulation.lower(), language.lower()
    records = load_index(index_file=index_path)
    

    if regulation is not None and regulation in ('gdpr','ai_act'):
        records = [record for record in records if record["regulation"] == regulation]
    elif regulation in ("", None):
        raise ValueError("Empty regulation parameter is not allowed. Pass a valid regulation parameter")
    else:
        raise ValueError("Invalid regulation parameter. Agent supports only GDPR and AI_ACT.")


    if language is not None and language in ('de', 'en'):
        records = [record for record in records if record['language'] == language]
    elif language in ("", None):
        raise ValueError("Empty language parameter is not allowed. Pass a valid language parameter")
    else:
        raise ValueError("Invalid language parameter. Agent only supports De and En languages")

    if not article.isdigit():
        raise ValueError("Invalid article number. Article number must only include numbers.")
    if article is not None and int(article) > 0:
        records = [record for record in records if record["article"] == str(article)]
    elif article in ("", None):
        raise ValueError("Empty Article number parameter is not allowed. Please pass a valid article number: AI_act (1-113), GDPR (1-99)")
    else:
        raise ValueError("Articles numbers cannot be negative. Please pass valid article number")
        # raise "Invalid article number. Please pass a valid article number"


    if len(records) == 0:
        raise ValueError(f" Article: {article} could not be found in the {regulation} regulation. Please pass a valid article number")
    
    records.sort(key=lambda record: int(record['paragraph']))
    return records

def follow_reference(index_path, source_chunk_id, target_article_number, regulation = None, language = None):
    # Path Validation
    if not isinstance(index_path, Path) and index_path is not None:
        if isinstance(index_path, str):
            raise TypeError(f"Enter path: '{index_path}' as string. Encapsulate path with Path() before calling function.")
        raise TypeError(f"Invaid File Path ('{index_path}).")
    elif index_path is None:
        raise ValueError("Index file path must be specified.")
    
    # source chunk id Validation
    if not isinstance(source_chunk_id, str) and source_chunk_id is not None:
        raise TypeError(f"Invalid parameter type: {type(source_chunk_id).__name__}. Need a string type.")
    elif source_chunk_id is None:
        raise ValueError("Source chunk id must be specified.")

    records = load_index(index_file=index_path)
    source_chunk = [record for record in records if record['chunk_id'] == source_chunk_id]

    if len(source_chunk) == 0:
        raise ValueError(f"Source chunk not found: {source_chunk_id}")
    
    # Regulation validation
    if not isinstance(regulation, str) and regulation is not None:
        raise TypeError(f"Invalid parameter type: {type(regulation).__name__}. Need a string type.")

    # Language Validation
    if not isinstance(language, str) and language is not None:
        raise TypeError(f"Invalid parameter type: {type(language).__name__}. Need a string type.")
    
    # Article Validation
    if not isinstance(target_article_number, str) and target_article_number is not None:
        raise TypeError(f"Invalid parameter type: {type(target_article_number).__name__}. Need a string type.")
    elif target_article_number is None:
        raise ValueError("article number must be specified.")
        
    if regulation is None or language is None:
        pattern = r"^(ai_act|gdpr)-(en|de)-article-\d+-paragraph-\d+$"
        match = re.match(pattern, source_chunk_id)
        if match:
            regulation, language = match.groups()
        else:
            raise ValueError("Invalid chunk id. Pass a valid source chunk id.")
    
    regulation, language = regulation.lower(), language.lower()


    target_records = get_article(index_path=index_path, article=target_article_number,regulation=regulation,language=language)
    # Should return source_chunk_id, retrieved target article, retrieved target chunks
    return {"source_chunk_id":source_chunk_id, "target_article":target_article_number, "retrieved_chunks":target_records}