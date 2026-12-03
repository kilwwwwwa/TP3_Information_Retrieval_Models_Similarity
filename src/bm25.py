import math
from collections import Counter

def bm25_score(query_tokens: list[str], document_tokens: list[str], corpus_statistics: dict, k1: float = 1.5, b: float = 0.75) -> float:
    N = corpus_statistics["N"]
    avgdl = corpus_statistics["avgdl"]
    df = corpus_statistics["df"]
    document_length = len(document_tokens)
    if document_length == 0 or avgdl == 0:
        return 0.0

    term_frequencies = Counter(document_tokens)
    score = 0.0
    for term in query_tokens:
        if term not in df:
            continue
        frequency = term_frequencies[term]
        if frequency == 0:
            continue
        idf = math.log(1 + ((N - df[term] + 0.5) / (df[term] + 0.5)))
        denominator = frequency + k1 * (1 - b + b * (document_length / avgdl))
        score += idf * frequency * (k1 + 1) / denominator
    return score
