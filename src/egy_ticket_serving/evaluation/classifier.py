"""TF-IDF and logistic regression ticket classifier, with settings chosen by grouped folds of train only."""

from collections.abc import Callable, Iterator, Sequence
from functools import partial
from statistics import fmean
from typing import Literal, NamedTuple
import warnings

from pydantic import BaseModel, ConfigDict, Field
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from egy_ticket_serving.contracts.dataset import ScenarioRecord, Split
from egy_ticket_serving.contracts.policy import RoutingLabel, UrgencyLabel
from egy_ticket_serving.datasets.manifest import arabic_fold


TASK_LABELS = {"routing": [label.value for label in RoutingLabel], "urgency": [label.value for label in UrgencyLabel]}


class FamilyGrid(BaseModel):
    model_config = ConfigDict(extra="forbid")

    analyzer: Literal["char_wb", "word"]
    ngram_ranges: list[tuple[int, int]] = Field(min_length=1)
    C: list[float] = Field(min_length=1)


class ClassifierConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0.0"]
    class_weight: Literal["balanced"]
    max_iter: int
    random_state: int
    folds: int
    fold_seeds: list[int] = Field(min_length=1)
    families: dict[str, FamilyGrid]


class Settings(NamedTuple):
    family: str
    ngram_range: tuple[int, int]
    C: float


def labels_for(records: Sequence[ScenarioRecord], task: str) -> list[str]:
    return [getattr(record, task).value for record in records]


def candidate_settings(config: ClassifierConfig, family: str) -> list[Settings]:
    grid = config.families[family]
    return [Settings(family, tuple(ngram_range), C) for ngram_range in grid.ngram_ranges for C in grid.C]


def build_classifier(settings: Settings, config: ClassifierConfig) -> Pipeline:
    analyzer = config.families[settings.family].analyzer
    # One-letter words count, as in the earlier word baseline. Character n-grams take no word pattern.
    words = {"token_pattern": r"(?u)\b\w+\b"} if analyzer == "word" else {}
    return Pipeline([
        ("features", TfidfVectorizer(
            preprocessor=arabic_fold, analyzer=analyzer, ngram_range=settings.ngram_range, **words)),
        ("classifier", LogisticRegression(
            C=settings.C, class_weight=config.class_weight, max_iter=config.max_iter, random_state=config.random_state)),
    ])


def fit_classifier(records: Sequence[ScenarioRecord], task: str, settings: Settings, config: ClassifierConfig) -> Pipeline:
    """Fit on train records only; an unfinished optimization is an error, not a quiet result."""
    if any(record.split is not Split.TRAIN for record in records):
        raise ValueError("the classifier accepts train records only")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return build_classifier(settings, config).fit([record.text for record in records], labels_for(records, task))


def train_folds(records: Sequence[ScenarioRecord], config: ClassifierConfig) -> Iterator[tuple[list[int], list[int]]]:
    """Grouped folds: every ticket of a scenario stays on one side. Repeats use a different shuffle each."""
    groups = [record.scenario_id for record in records]
    for seed in config.fold_seeds:
        for fit, held_out in GroupKFold(config.folds, shuffle=True, random_state=seed).split(groups, groups=groups):
            yield fit.tolist(), held_out.tolist()


def out_of_fold_predictions(
    records: Sequence[ScenarioRecord], task: str, settings: Settings, config: ClassifierConfig
) -> list[list[str]]:
    """One full list of held-out predictions per repeat."""
    folds = list(train_folds(records, config))
    repeats = []
    for start in range(0, len(folds), config.folds):
        predicted: list[str] = [""] * len(records)
        for fit, held_out in folds[start:start + config.folds]:
            model = fit_classifier([records[index] for index in fit], task, settings, config)
            for index, label in zip(held_out, model.predict([records[index].text for index in held_out]), strict=True):
                predicted[index] = str(label)
        repeats.append(predicted)
    return repeats


def macro_f1_of(gold: Sequence[str], predicted: Sequence[str], task: str) -> float:
    return float(f1_score(gold, predicted, labels=TASK_LABELS[task], average="macro", zero_division=0))


def _grid_row(settings: Settings, records: Sequence[ScenarioRecord], task: str, config: ClassifierConfig) -> dict:
    gold = labels_for(records, task)
    repeats = [macro_f1_of(gold, predicted, task) for predicted in out_of_fold_predictions(records, task, settings, config)]
    return {"settings": settings._asdict(), "macro_f1": fmean(repeats), "macro_f1_per_repeat": repeats}


def choose_settings(
    train: Sequence[ScenarioRecord], task: str, config: ClassifierConfig, run: Callable = map
) -> dict[str, dict]:
    """Score the whole grid on train folds. The best mean macro-F1 wins; the first listed setting breaks a tie."""
    if any(record.split is not Split.TRAIN for record in train):
        raise ValueError("settings are chosen from train records only")
    chosen = {}
    for family in config.families:
        rows = list(run(partial(_grid_row, records=train, task=task, config=config), candidate_settings(config, family)))
        best = max(rows, key=lambda row: row["macro_f1"])
        chosen[family] = {"best": best["settings"], "macro_f1": best["macro_f1"], "grid": rows}
    return chosen
