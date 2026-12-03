import math

def jaccard_similarity(ens_a: set, ens_b: set) -> float:
    intersection = len(ens_a & ens_b)
    union = len(ens_a | ens_b)
    if union == 0:
        return 1.0
    return intersection / union

def dice_similarity(ens_a: set, ens_b: set) -> float:
    intersection = len(ens_a & ens_b)
    total = len(ens_a) + len(ens_b)
    if total == 0:
        return 1.0
    return (2 * intersection) / total

def dot_product(vecteur_a: list[float], vecteur_b: list[float]) -> float:
    return sum(a * b for a, b in zip(vecteur_a, vecteur_b))

def vector_norm(vecteur: list[float]) -> float:
    return math.sqrt(sum(value ** 2 for value in vecteur))

def cosine_similarity(vecteur_a: list[float], vecteur_b: list[float]) -> float:
    norm_a = vector_norm(vecteur_a)
    norm_b = vector_norm(vecteur_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product(vecteur_a, vecteur_b) / (norm_a * norm_b)
