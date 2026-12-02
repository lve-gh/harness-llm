from pathlib import Path

import httpx

from evalh.runner.api import Endpoint, ModelClient
from evalh.runner.cache import ResponseCache
from evalh.runner.run import Prepared, Summary, evaluate
from evalh.tasks.config import TaskConfig
from evalh.tasks.registry import BoolTask


async def demo(output: Path) -> tuple[Summary, Path]:
    task = BoolTask(
        TaskConfig.model_validate(
            {
                "name": "demo-bool",
                "type": "bool",
                "dataset": {"id": "synthetic/demo", "split": "demo"},
                "template": "{{ question }}",
                "answer": "answer",
            }
        )
    )
    rows = list(
        enumerate(
            [
                {"question": "Is water wet?", "answer": "yes"},
                {"question": "Is two greater than four?", "answer": "no"},
                {"question": "Is the Earth a planet?", "answer": "yes"},
            ]
        )
    )
    prepared = Prepared(task, "zero-shot", task.prepare("zero-shot", rows, []), 0, 42)

    def respond(request: httpx.Request) -> httpx.Response:
        answer = "no" if b"greater" in request.content else "yes"
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})

    with ResponseCache(output / "responses.sqlite3") as cache:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            client = ModelClient(
                http, Endpoint("https://mock.invalid/v1", namespace="demo"), cache, 1
            )
            return await evaluate(client, "mock-fixture", prepared, output / "runs")
