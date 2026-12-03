import re

def preprocess(text: str) -> list[str]:
    """Convertit le texte en minuscules et extrait les tokens alphanumériques."""
    if not text:
        return []
    return re.findall(r"\b\w+\b", text.lower())
