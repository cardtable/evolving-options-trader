from __future__ import annotations

from collections import Counter

import numpy as np

from swingopt.constants import REGIMES
from swingopt.news.tokenizer import tokenize


class WOAM:
    def __init__(self, alpha: float = 0.01, vocab: list[str] | None = None):
        self.alpha = alpha
        self.vocab = vocab or []
        self.woam: dict[str, dict[str, float]] = {}

    def fit(self, headlines_by_day: dict[str, list[str]], labels_by_day: dict[str, str]) -> WOAM:
        word_class_counts = {k: Counter() for k in REGIMES}
        class_doc_counts = Counter()
        vocab_counter = Counter()

        for day, headlines in headlines_by_day.items():
            label = labels_by_day.get(day)
            if label not in REGIMES:
                continue
            class_doc_counts[label] += 1
            words = set()
            for h in headlines:
                words.update(tokenize(h))
            for w in words:
                word_class_counts[label][w] += 1
                vocab_counter[w] += 1

        self.vocab = [w for w, _ in vocab_counter.most_common(3000)]
        total_docs = sum(class_doc_counts.values()) or 1
        global_word = Counter()
        for c in word_class_counts.values():
            global_word.update(c)

        for w in self.vocab:
            self.woam[w] = {}
            for k in REGIMES:
                p_w_k = (word_class_counts[k][w] + self.alpha) / (
                    sum(word_class_counts[k].values()) + self.alpha * len(self.vocab)
                )
                w_not_k = global_word[w] - word_class_counts[k][w]
                denom = sum(global_word.values()) - sum(word_class_counts[k].values()) + self.alpha * len(self.vocab)
                p_w_not_k = (w_not_k + self.alpha) / denom
                self.woam[w][k] = float(np.log(p_w_k / p_w_not_k))
        return self

    def score_headline(self, text: str, time_weight: float = 1.0) -> dict[str, float]:
        counts = Counter(tokenize(text))
        scores = {k: 0.0 for k in REGIMES}
        for w, c in counts.items():
            if w not in self.woam:
                continue
            for k in REGIMES:
                scores[k] += c * self.woam[w][k] * time_weight
        return scores

    def day_features(self, headlines: list[tuple[str, float]]) -> dict[str, float]:
        agg = {k: 0.0 for k in REGIMES}
        for text, tw in headlines:
            for k, v in self.score_headline(text, tw).items():
                agg[k] += v
        return agg

    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "vocab": self.vocab, "woam": self.woam}

    @classmethod
    def from_dict(cls, data: dict) -> WOAM:
        obj = cls(alpha=data["alpha"], vocab=data["vocab"])
        obj.woam = data["woam"]
        return obj
