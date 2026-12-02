from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Slug = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]*$")]
PromptName = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
TaskKind = Literal["multiple_choice", "numeric", "bool", "generation"]
Metric = Literal["accuracy", "exact_match", "extraction_rate"]
Label = str | int | bool


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetConfig(Config):
    id: str
    subset: str = "default"
    split: str
    few_shot_split: str | None = None
    limit: int = Field(default=30, gt=0)

    @model_validator(mode="after")
    def disjoint_splits(self) -> "DatasetConfig":
        if self.few_shot_split == self.split:
            raise ValueError("few-shot and evaluation splits must differ")
        return self


class ExtractConfig(Config):
    regex: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    aliases: dict[str, str] = Field(default_factory=dict)


class GenerationConfig(Config):
    max_tokens: int = Field(default=32, gt=0)
    temperature: float = Field(default=0, ge=0, le=2)
    beam_search: bool = False


class PromptConfig(Config):
    template: str | None = None
    few_shot: int = Field(ge=0)


class TaskConfig(Config):
    name: Slug
    type: TaskKind
    dataset: DatasetConfig
    template: str
    answer: str
    answer_map: dict[Label, str] = Field(default_factory=dict)
    few_shot_answers: dict[str, str] = Field(default_factory=dict)
    reference_regex: str | None = None
    extract: ExtractConfig = Field(default_factory=ExtractConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    metrics: tuple[Metric, ...] = ("accuracy", "extraction_rate")
    few_shot: int = Field(default=0, ge=0)
    prompts: dict[PromptName, PromptConfig] = Field(
        default_factory=lambda: {
            "zero-shot": PromptConfig(few_shot=0),
            "3-shot": PromptConfig(few_shot=3),
        },
    )

    @model_validator(mode="after")
    def validate_metrics(self) -> "TaskConfig":
        if not self.metrics or len(self.metrics) != len(set(self.metrics)):
            raise ValueError("metrics must be nonempty and unique")
        if self.type == "multiple_choice" and not self.extract.labels:
            raise ValueError("multiple-choice tasks require extract.labels")
        return self


class MatrixConfig(Config):
    models: tuple[str, ...] = Field(min_length=1)
    tasks: tuple[Slug, ...] = Field(min_length=1)
    prompts: tuple[PromptName, ...] = Field(min_length=1)
    limit: int | None = Field(default=None, gt=0)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def unique_axes(self) -> "MatrixConfig":
        for axis in (self.models, self.tasks, self.prompts):
            if len(axis) != len(set(axis)) or any(not item.strip() for item in axis):
                raise ValueError("matrix axes must contain nonempty, unique values")
        return self


def read_yaml(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: {error}") from error
