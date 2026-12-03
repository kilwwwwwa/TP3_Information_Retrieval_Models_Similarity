from src.boolean_model import build_inverted_index, query_program

def test_boolean_queries():
    docs = {"D1": ["machine", "learning"], "D2": ["information", "retrieval"]}
    idx = build_inverted_index(docs)
    all_docs = set(docs.keys())
    assert query_program("machine AND learning", idx, all_docs) == {"D1"}
    assert query_program("NOT machine", idx, all_docs) == {"D2"}
    assert query_program("unknown", idx, all_docs) == set()
