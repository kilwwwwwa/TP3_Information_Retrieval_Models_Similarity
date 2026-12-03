import re
from collections import defaultdict

def build_inverted_index(tokenized_documents: dict[str, list[str]]) -> dict[str, set[str]]:
    inverted_index = defaultdict(set)
    for doc_id, tokens in tokenized_documents.items():
        for term in tokens:
            inverted_index[term].add(doc_id)
    return dict(inverted_index)

def boolean_and(ens_a: set[str], ens_b: set[str]) -> set[str]:
    return ens_a & ens_b

def boolean_or(ens_a: set[str], ens_b: set[str]) -> set[str]:
    return ens_a | ens_b

def boolean_not(ens: set[str], tous_documents: set[str]) -> set[str]:
    return tous_documents - ens

def query_program(query: str, inverted_index: dict[str, set[str]], tous_documents: set[str]) -> set[str]:
    tokens = re.findall(r"\(|\)|AND|OR|NOT|[a-zA-Z0-9_]+", query.upper())
    position = 0

    def parse_or():
        nonlocal position
        result = parse_and()
        while position < len(tokens) and tokens[position] == "OR":
            position += 1
            result = boolean_or(result, parse_and())
        return result

    def parse_and():
        nonlocal position
        result = parse_not()
        while position < len(tokens) and tokens[position] == "AND":
            position += 1
            result = boolean_and(result, parse_not())
        return result

    def parse_not():
        nonlocal position
        if position < len(tokens) and tokens[position] == "NOT":
            position += 1
            return boolean_not(parse_not(), tous_documents)
        return parse_primary()

    def parse_primary():
        nonlocal position
        if position >= len(tokens):
            raise ValueError("Requête incomplète")
        token = tokens[position]
        if token == "(":
            position += 1
            result = parse_or()
            if position >= len(tokens) or tokens[position] != ")":
                raise ValueError("Parenthèse fermante manquante")
            position += 1
            return result
        if token in ("AND", "OR", "NOT", ")"):
            raise ValueError("Expression invalide")
        position += 1
        return inverted_index.get(token.lower(), set())

    result = parse_or()
    if position != len(tokens):
        raise ValueError("Requête invalide")
    return result
