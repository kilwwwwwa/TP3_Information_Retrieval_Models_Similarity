from src.vector_space_model import build_vocabulary, compute_df, compute_idf, build_tfidf_matrix, build_query_vector, calculate_cosine_scores

def test_vsm():
    docs = {"D1": ["machine", "learning"], "D2": ["retrieval"]}
    vocab = build_vocabulary(docs)
    df = compute_df(docs, vocab)
    idf = compute_idf(df, len(docs))
    mat = build_tfidf_matrix(docs, vocab, idf)
    q_vec = build_query_vector(["machine", "unknown"], vocab, idf)
    scores = calculate_cosine_scores(mat, q_vec, vocab)
    assert scores["D1"] > 0.0
    assert scores["D2"] == 0.0
