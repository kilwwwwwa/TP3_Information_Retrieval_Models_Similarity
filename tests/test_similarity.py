from src.similarity import jaccard_similarity, dice_similarity, cosine_similarity

def test_similarity_measures():
    a = {"machine", "learning", "data"}
    b = {"machine", "retrieval", "data"}
    assert jaccard_similarity(a, b) == 0.5
    assert round(dice_similarity(a, b), 4) == 0.6667
    assert jaccard_similarity(set(), set()) == 1.0
    assert cosine_similarity([1, 1, 0], [1, 0, 1]) == 0.5
    assert cosine_similarity([0, 0, 0], [1, 0, 1]) == 0.0
