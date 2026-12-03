import math
from collections import Counter
from src.similarity import cosine_similarity

def build_vocabulary(tokenized_documents: dict[str, list[str]]) -> list[str]:
    return sorted(set(term for tokens in tokenized_documents.values() for term in tokens))

def compute_df(tokenized_documents: dict[str, list[str]], vocabulaire: list[str]) -> dict[str, int]:
    return {
        term: sum(1 for tokens in tokenized_documents.values() if term in tokens)
        for term in vocabulaire
    }

def compute_idf(df: dict[str, int], n_documents: int) -> dict[str, float]:
    return {
        term: (math.log(n_documents / freq) if freq > 0 else 0.0)
        for term, freq in df.items()
    }

def build_tfidf_matrix(tokenized_documents: dict[str, list[str]], vocabulaire: list[str], idf: dict[str, float]) -> dict[str, dict[str, float]]:
    matrix = {}
    for doc_id, tokens in tokenized_documents.items():
        tf_counts = Counter(tokens)
        matrix[doc_id] = {term: tf_counts[term] * idf[term] for term in vocabulaire}
    return matrix

def build_query_vector(requette_tokens: list[str], vocabulaire: list[str], idf: dict[str, float]) -> dict[str, float]:
    query_tf = Counter(requette_tokens)
    return {term: query_tf[term] * idf[term] for term in vocabulaire}

def calculate_cosine_scores(tfidf_matrix: dict[str, dict[str, float]], query_vector: dict[str, float], vocabulaire: list[str]) -> dict[str, float]:
    scores = {}
    query_values = [query_vector[term] for term in vocabulaire]
    for doc_id, document_vector in tfidf_matrix.items():
        document_values = [document_vector[term] for term in vocabulaire]
        scores[doc_id] = cosine_similarity(query_values, document_values)
    return scores
