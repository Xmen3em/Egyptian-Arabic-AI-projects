"""Load the exported clf-v1 classifier and label tickets with it, without any training library.

The model file is plain JSON, pinned by SHA-256 in its manifest. It was exported once by
evaluation.export_classifier. This module can only read it: nothing here fits or updates a model.
"""

from collections import Counter
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import re

from egy_ticket_serving.datasets.manifest import arabic_fold


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "configs" / "clf-v1-manifest.json"
REPEATED_SPACE = re.compile(r"\s\s+")


def character_ngrams(text: str, shortest: int, longest: int) -> list[str]:
    """scikit-learn's char_wb n-grams: pieces of each word, padded with one space on both sides."""
    pieces = []
    for word in REPEATED_SPACE.sub(" ", text).split():
        padded = f" {word} "
        for size in range(shortest, longest + 1):
            pieces.append(padded[:size])
            pieces += [padded[start:start + size] for start in range(1, len(padded) - size + 1)]
            if size >= len(padded):
                break  # a word shorter than the window is counted once
    return pieces


class _TaskModel:
    def __init__(self, raw: dict):
        self.classes: list[str] = raw["classes"]
        self.shortest, self.longest = raw["ngram_range"]
        self.intercept: list[float] = raw["intercept"]
        # n-gram -> (inverse document frequency, one weight per class)
        self.features = {
            ngram: (idf, weights) for ngram, idf, weights in zip(raw["ngrams"], raw["idf"], raw["weights"], strict=True)
        }

    def scores(self, text: str) -> dict[str, float]:
        counts = Counter(piece for piece in character_ngrams(arabic_fold(text), self.shortest, self.longest) if piece in self.features)
        values = {piece: count * self.features[piece][0] for piece, count in counts.items()}
        length = sqrt(sum(value * value for value in values.values())) or 1.0
        totals = list(self.intercept)
        for piece, value in values.items():
            for index, weight in enumerate(self.features[piece][1]):
                totals[index] += weight * value / length
        return dict(zip(self.classes, totals, strict=True))


class FrozenClassifier:
    def __init__(self, raw: dict, manifest: dict):
        self.manifest = manifest
        self._tasks = {task: _TaskModel(model) for task, model in raw["tasks"].items()}

    def scores(self, text: str, task: str) -> dict[str, float]:
        return self._tasks[task].scores(text)

    def predict(self, text: str, task: str) -> str:
        scores = self.scores(text, task)
        return max(scores, key=scores.get)


def read_pinned(path: Path, expected_sha256: str, name: str) -> dict:
    """Read a pinned JSON file. Fail loudly when it is missing or different; never use a substitute."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{name} not found: {path}. Either restore it from Git, "
            "or set label_model: prompt-v1 in the runtime config to serve the version 1 prompt."
        )
    # Git may check the file out with Windows line endings; the pinned hash is of the committed bytes.
    content = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"{name} does not match its pinned SHA-256: {path}")
    return json.loads(content)


def load_frozen_classifier(manifest_path: Path = MANIFEST, *, root: Path = ROOT) -> FrozenClassifier:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw = read_pinned(root / manifest["model_file"], manifest["model_sha256"], "classifier model file")
    return FrozenClassifier(raw, manifest)
