"""Decide whether a person should check a ticket, from the urgency classifier and the keyword list.

The rule reads a pinned file with two cut-offs and a frozen keyword list. Nothing here can fit or
change them. It looks for urgent or uncertain tickets; it does not detect the policy's own review
reasons, such as a request outside the policy.
"""

from collections.abc import Mapping
import json
from math import exp
from pathlib import Path
import re

from egy_ticket_serving.frozen_classifier import ROOT, read_pinned


MANIFEST = ROOT / "configs" / "review-rule-v1-manifest.json"
WORD = re.compile(r"\w+")


def probabilities(scores: Mapping[str, float]) -> dict[str, float]:
    highest = max(scores.values())
    weights = {label: exp(score - highest) for label, score in scores.items()}
    total = sum(weights.values())
    return {label: weight / total for label, weight in weights.items()}


class ReviewRule:
    def __init__(self, raw: dict, manifest: dict):
        self.manifest = manifest
        self.minimum_top_probability: float = raw["minimum_top_probability"]
        self.minimum_gap: float = raw["minimum_gap"]
        self.label_order: list[str] = raw["keyword_list"]["label_order"]
        self.keywords = {label: frozenset(words) for label, words in raw["keyword_list"]["keywords"].items()}

    def keyword_label(self, text: str) -> str:
        """The keyword baseline's urgency: most distinct hits; the first label in order wins a tie."""
        words = set(WORD.findall(text.lower()))
        return max(self.label_order, key=lambda label: (len(self.keywords[label] & words), -self.label_order.index(label)))

    def triggers(self, text: str, urgency_scores: Mapping[str, float]) -> list[str]:
        """Every condition that asks for a person. An empty list means needs_review is false."""
        ranked = sorted(probabilities(urgency_scores).items(), key=lambda item: -item[1])
        (label, top), (_, second) = ranked[0], ranked[1]
        conditions = {
            "predicted_high": label == "HIGH",
            "low_probability": top < self.minimum_top_probability,
            "small_gap": top - second < self.minimum_gap,
            "keyword_high": label != "HIGH" and self.keyword_label(text) == "HIGH",
        }
        return [name for name, met in conditions.items() if met]


def load_review_rule(manifest_path: Path = MANIFEST, *, root: Path = ROOT) -> ReviewRule:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw = read_pinned(root / manifest["rule_file"], manifest["rule_sha256"], "review rule file")
    return ReviewRule(raw, manifest)
