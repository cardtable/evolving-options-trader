import re
from collections import Counter

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "as",
    "by", "with", "from", "is", "are", "was", "were", "be", "been", "being", "have",
    "has", "had", "do", "does", "did", "will", "would", "could", "should", "may",
    "might", "must", "shall", "can", "it", "its", "this", "that", "these", "those",
}


def tokenize(text: str) -> list[str]:
    text = re.sub(r"[^a-z0-9\s\-]", " ", text.lower())
    return [t for t in text.split() if len(t) > 2 and t not in STOPWORDS]
