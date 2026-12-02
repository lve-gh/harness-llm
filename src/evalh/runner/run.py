import asyncio
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict

from evalh.io import fingerprint, json_text, write_atomic
from evalh.report.metrics import Estimate, bootstrap
from evalh.runner.api import ModelClient
from evalh.tasks.config import Metric
from evalh.tasks.data import DatasetStore, sample
from evalh.tasks.registry import Example, Task

logger = logging.getLogger(__name__)


class Result(TypedDict):
    id: str
    prompt: str
    expected: str
    response: str
    extracted: str | None
    correct: bool


class Summary(TypedDict):
    run_id: str
    model: str
    task: str
    prompt: str
    dataset: dict[str, str | int | None]
    data_hash: str
    config_hash: str
    endpoint_hash: str
    generation: dict[str, int | float | bool]
    few_shot: int
    seed: int
    count: int
    metrics: dict[Metric, Estimate]


@dataclass(frozen=True)
class Prepared:
    task: Task
    variant: str
    examples: list[Example]
    few_shot: int
    seed: int


def prepare(
    store: DatasetStore,
    task: Task,
    variant: str,
    limit: int | None,
    seed: int,
) -> Prepared:
    spec = task.config.dataset
    count = task.prompt_config(variant).few_shot
    rows = sample(store.load(spec, spec.split), limit or spec.limit, seed)
    shots = []
    if count:
        if spec.few_shot_split is None:
            raise ValueError(f"{task.config.name}: few_shot_split is required for {variant}")
        shots = sample(store.load(spec, spec.few_shot_split), count, seed)
        if len(shots) != count:
            raise ValueError(f"{task.config.name}: few-shot split has fewer than {count} rows")
    return Prepared(task, variant, task.prepare(variant, rows, shots), count, seed)


async def evaluate(
    client: ModelClient,
    model: str,
    prepared: Prepared,
    output: Path,
) -> tuple[Summary, Path]:
    task = prepared.task
    config = task.config
    data_hash = fingerprint([asdict(example) for example in prepared.examples])
    config_hash = fingerprint(config.model_dump(mode="json"))
    run_id = fingerprint(
        [
            1,
            client.endpoint.identity,
            model,
            config_hash,
            prepared.variant,
            data_hash,
            prepared.seed,
        ]
    )[:24]
    directory = output / run_id
    logger.info(
        "run_started",
        extra={
            "fields": {
                "run_id": run_id,
                "model": model,
                "task": config.name,
                "prompt": prepared.variant,
                "count": len(prepared.examples),
            }
        },
    )

    async def evaluate_one(example: Example) -> Result:
        raw = await client.complete(model, example.prompt, config.generation, prepared.seed)
        extracted = task.extract(raw)
        return {
            "id": example.id,
            "prompt": example.prompt,
            "expected": example.expected,
            "response": raw,
            "extracted": extracted,
            "correct": example.expected == extracted,
        }

    async with asyncio.TaskGroup() as group:
        work = [group.create_task(evaluate_one(example)) for example in prepared.examples]
    results = [item.result() for item in work]
    scores = {
        metric: bootstrap(
            [
                row["extracted"] is not None if metric == "extraction_rate" else row["correct"]
                for row in results
            ],
            seed=prepared.seed,
        )
        for metric in config.metrics
    }
    summary: Summary = {
        "run_id": run_id,
        "model": model,
        "task": config.name,
        "prompt": prepared.variant,
        "dataset": config.dataset.model_dump(),
        "data_hash": data_hash,
        "config_hash": config_hash,
        "endpoint_hash": client.endpoint.identity,
        "generation": config.generation.model_dump(),
        "few_shot": prepared.few_shot,
        "seed": prepared.seed,
        "count": len(results),
        "metrics": scores,
    }
    write_atomic(directory / "predictions.jsonl", (json_text(row) + "\n" for row in results))
    write_atomic(directory / "summary.json", [json_text(summary) + "\n"])
    logger.info("run_completed", extra={"fields": {"run_id": run_id, "metrics": scores}})
    return summary, directory
