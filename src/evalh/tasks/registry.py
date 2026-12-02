from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from jinja2 import StrictUndefined, Template, Undefined
from jinja2.sandbox import SandboxedEnvironment

from evalh.extract import Extractor, canonical
from evalh.tasks.config import PromptConfig, TaskConfig, TaskKind, read_yaml

Row = dict[str, Any]


@dataclass(frozen=True)
class Example:
    id: str
    prompt: str
    expected: str


class Task:
    kind: TaskKind

    def __init__(self, config: TaskConfig) -> None:
        self.config = config
        self.extract = Extractor(self.kind, config.extract)
        self.env = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False)
        self.env.filters["choice_label"] = lambda index: config.extract.labels[int(index)]
        self.reference = self.env.compile_expression(config.answer, undefined_to_none=False)
        self.template = self.env.from_string(config.template)
        self.variants = {
            name: self.env.from_string(prompt.template) if prompt.template else self.template
            for name, prompt in config.prompts.items()
        }
        self.reference_extractor = (
            Extractor(
                self.kind,
                config.extract.model_copy(
                    update={"regex": (config.reference_regex,)},
                ),
            )
            if config.reference_regex
            else None
        )

    def prompt_config(self, name: str) -> PromptConfig:
        if name == "default":
            return PromptConfig(few_shot=self.config.few_shot)
        try:
            return self.config.prompts[name]
        except KeyError as error:
            raise ValueError(f"{self.config.name}: unknown prompt {name!r}") from error

    def example(self, index: int, row: Row, template: Template) -> Example:
        reference = self.reference(**row)
        if isinstance(reference, Undefined) or reference is None:
            raise ValueError(f"{self.config.name}: missing reference at row {index}")
        mapped = self.config.answer_map.get(reference, str(reference))
        if self.reference_extractor:
            expected = self.reference_extractor(mapped)
        else:
            expected = canonical(mapped, self.kind, self.config.extract)
        if expected is None:
            raise ValueError(f"{self.config.name}: invalid reference at row {index}")
        return Example(str(index), template.render(**row).strip(), expected)

    def prepare(
        self,
        variant: str,
        rows: list[tuple[int, Row]],
        shots: list[tuple[int, Row]],
    ) -> list[Example]:
        template = self.variants.get(variant, self.template)
        demo = [self.example(index, row, template) for index, row in shots]
        display = self.config.few_shot_answers
        prefix = "".join(
            f"{example.prompt}\n{display.get(example.expected, example.expected)}\n\n"
            for example in demo
        )
        examples = [self.example(index, row, template) for index, row in rows]
        return [
            Example(example.id, prefix + example.prompt, example.expected) for example in examples
        ]


class MultipleChoiceTask(Task):
    kind = "multiple_choice"


class NumericTask(Task):
    kind = "numeric"


class BoolTask(Task):
    kind = "bool"


class GenerationTask(Task):
    kind = "generation"


class Registry:
    types: ClassVar[dict[TaskKind, type[Task]]] = {
        "multiple_choice": MultipleChoiceTask,
        "numeric": NumericTask,
        "bool": BoolTask,
        "generation": GenerationTask,
    }

    def __init__(self, directory: Path) -> None:
        self.tasks: dict[str, Task] = {}
        for path in sorted((*directory.glob("*.yaml"), *directory.glob("*.yml"))):
            config = TaskConfig.model_validate(read_yaml(path))
            if config.name in self.tasks:
                raise ValueError(f"duplicate task {config.name!r} in {path}")
            self.tasks[config.name] = self.types[config.type](config)
        if not self.tasks:
            raise ValueError(f"no YAML tasks found in {directory}")

    def get(self, name: str) -> Task:
        try:
            return self.tasks[name]
        except KeyError as error:
            raise ValueError(f"unknown task {name!r}") from error
