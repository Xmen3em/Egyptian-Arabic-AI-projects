"""Find the store's danger words in a ticket, whatever the sorting model says about it.

The words are in configs/store-danger-words-v1.yaml, whose header explains how an entry is written.
"""

from pathlib import Path
import re
import unicodedata

import yaml

from egy_ticket_serving.datasets.manifest import arabic_fold
from egy_ticket_serving.frozen_classifier import ROOT


DANGER_WORDS = ROOT / "configs" / "store-danger-words-v1.yaml"
WORD = re.compile(r"[^\W_]+")
# A word as the customer wrote it, together with its vowel marks and invisible characters.
WRITTEN = re.compile(r"(?:[^\W_]|[\u0610-\u061a\u064b-\u065f\u0670\u200b-\u200f\u2060-\u2069])+")
# And, so, with, for and the: Arabic writes them together with the word that follows.
ATTACHED = "[وف]?(?:ال|بال|لل|[بل])?"

type _Words = list[re.Pattern[str]]


def _plain(text: str) -> str:
    """The project's Arabic folding, without vowel marks, invisible characters and stretched letters."""
    kept = "".join(
        character for character in arabic_fold(text)
        if character != "ـ" and unicodedata.category(character) not in {"Mn", "Cf"})
    return re.sub(r"(\w)\1{2,}", r"\1", re.sub(r"([a-z])\1+", r"\1", kept))


def _pattern(word: str, *, any_word: bool = False) -> re.Pattern[str]:
    """What one word of the file matches. Only an everyday phrase may use a * alone, for any one word."""
    pieces = _plain(word).split("*")
    if not all(WORD.fullmatch(piece) for piece in pieces if piece) or not (any(pieces) or any_word):
        raise ValueError(f"a word in the danger word file may hold only letters, digits and *, and needs letters: {word!r}")
    return re.compile(ATTACHED + r"\w*".join(pieces))


def _entry(text: str) -> list[_Words]:
    """Split "a|b + c" into its parts. Each part needs one of its words in the ticket."""
    return [[_pattern(word.strip()) for word in part.split("|")] for part in text.split("+")]


class DangerWords:
    def __init__(self, raw: dict):
        entries = [entry for kind in raw["danger"].values() for entry in kind]
        if repeated := sorted({entry for entry in entries if entries.count(entry) > 1}):
            raise ValueError(f"these danger words are written twice: {repeated}")
        if empty := [kind for kind, words in raw["danger"].items() if not words]:
            raise ValueError(f"these kinds of danger have no words: {empty}")
        self._entries = [_entry(entry) for entry in entries]
        self._everyday = [[_pattern(word, any_word=True) for word in phrase.split()] for phrase in raw["everyday"]]

    def find(self, ticket: str) -> list[str]:
        """The danger words in the ticket, as the customer wrote them and in the same order."""
        written = WRITTEN.findall(ticket)
        words = [_plain(word) for word in written]
        ignored = {
            position
            for phrase in self._everyday for start in range(len(words) - len(phrase) + 1)
            if all(pattern.fullmatch(word) for pattern, word in zip(phrase, words[start:]))
            for position in range(start, start + len(phrase))}
        found: set[int] = set()
        for entry in self._entries:
            parts = [
                {position for position, word in enumerate(words)
                 if position not in ignored and any(pattern.fullmatch(word) for pattern in part)}
                for part in entry]
            if all(parts):
                found.update(*parts)
        return list(dict.fromkeys(written[position] for position in sorted(found)))


def load_danger_words(path: Path = DANGER_WORDS) -> DangerWords:
    return DangerWords(yaml.safe_load(path.read_text(encoding="utf-8")))
