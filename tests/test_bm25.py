from src.bm25 import bm25_score

def test_bm25():
    stats = {"N": 2, "avgdl": 2.0, "df": {"machine": 1, "learning": 1}}
    s_default = bm25_score(["machine"], ["machine", "learning"], stats, k1=1.5, b=0.75)
    s_b0 = bm25_score(["machine"], ["machine", "learning"], stats, k1=1.5, b=0.0)
    s_unseen = bm25_score(["unknown"], ["machine", "learning"], stats)
    assert s_default > 0
    assert s_b0 > 0
    assert s_unseen == 0.0
