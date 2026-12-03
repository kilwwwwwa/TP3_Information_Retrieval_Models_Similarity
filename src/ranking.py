from src.bm25 import bm25_score

def rank_bm25(query_tokens: list[str], tokenized_documents: dict[str, list[str]], corpus_statistics: dict, k1: float = 1.5, b: float = 0.75) -> list[tuple[str, float]]:
    scores = {
        doc_id: bm25_score(query_tokens, tokens, corpus_statistics, k1, b)
        for doc_id, tokens in tokenized_documents.items()
    }
    return sorted(scores.items(), key=lambda x: (-round(x[1], 10), x[0]))
