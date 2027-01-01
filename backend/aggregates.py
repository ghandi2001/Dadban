"""Whitelist research outputs before serving them to the dashboard."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, model_validator

Counts = dict[str, NonNegativeInt]
Percent = Annotated[float, Field(ge=0, le=100.0000001)]


class Public(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Manifest(Public):
    source: str
    revision: str
    sha256: str
    processed_sha256: str
    pipeline_sha256: str
    python: str
    seed: int
    total: NonNegativeInt
    retained: NonNegativeInt
    groups: NonNegativeInt
    reviewed: NonNegativeInt
    splits: Counts
    quarantine: Counts
    missing: Counts
    languages: Counts
    categories: Counts
    group_overlap: Literal[0]


class PerLabel(Public):
    precision: float
    recall: float
    f1: float = Field(alias="f1-score")
    support: float


class ErrorCount(Public):
    expected: str
    predicted: str
    count: NonNegativeInt


class Calibration(Public):
    bin: int
    count: NonNegativeInt
    accuracy: float
    confidence: float


class Survey(Public):
    participants: NonNegativeInt
    positive: NonNegativeInt
    missing: NonNegativeInt
    ratings: Counts
    participant_bootstrap_95: tuple[Percent, Percent] | None = None


class Details(Public):
    target: Literal["intent", "category"] | None = None
    classes: dict[str, PerLabel | float] | None = None
    accuracy_wilson_95: tuple[Percent, Percent] | None = None
    correct: NonNegativeInt | None = None
    errors: list[ErrorCount] | None = None
    calibration: list[Calibration] | None = None
    bleu_signature: str | None = None
    survey: Survey | None = None


class Classifier(Public):
    target: Literal["intent", "category"]
    dataset: str
    seed: int
    classes: list[str]
    training_count: int
    sklearn: str
    numpy: str
    code_sha256: str


class Evaluation(Public):
    run: str
    metrics: dict[str, Percent]
    counts: Counts
    details: Details
    cases_sha256: str | None = None
    model: Classifier | None = None

    @model_validator(mode="after")
    def verify_totals(self):
        if not self.cases_sha256 and not self.model:
            raise ValueError("Missing run provenance")
        if self.metrics.keys() != self.counts.keys() or not all(self.counts.values()):
            raise ValueError("Missing metric denominators")
        if "relevance" in self.metrics:
            survey = self.details.survey
            if (
                not survey
                or sum(survey.ratings.values()) != self.counts["relevance"]
                or not survey.participants
            ):
                raise ValueError("Missing participant evidence")
            positive = sum(survey.ratings.get(k, 0) for k in ("4", "5"))
            if (
                positive != survey.positive
                or abs(
                    self.metrics["relevance"]
                    - 100 * positive / self.counts["relevance"]
                )
                > 1e-8
            ):
                raise ValueError("Inconsistent relevance")
        return self
