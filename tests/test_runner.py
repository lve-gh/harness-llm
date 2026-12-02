import asyncio
import json
import os
from pathlib import Path

import httpx
import pytest
import respx

from evalh.cli import main
from evalh.report.metrics import bootstrap
from evalh.runner.api import Endpoint, ModelClient
from evalh.runner.cache import ResponseCache
from evalh.tasks.config import GenerationConfig

URL = "http://localhost:9000/v1/chat/completions"


def answer(text: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


@pytest.mark.usefixtures("mock_data")
def test_cli_matrix_and_resume(
    tmp_path: Path,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("EVALH_BASE_URL", "http://localhost:9000/v1/")
    monkeypatch.setenv("EVALH_API_KEY", "fake-token")
    config = tmp_path / "matrix.yaml"
    config.write_text(
        "models: [model-a, model-b]\ntasks: [boolq]\nprompts: [zero-shot, 3-shot]\nlimit: 3\n",
        encoding="utf-8",
    )
    route = respx_mock.post(URL).mock(
        side_effect=[answer("yes"), httpx.Response(400), *[answer("yes") for _ in range(11)]]
    )
    args = ["matrix", str(config), "--output", str(tmp_path / "results")]
    assert main(args) == 1
    result = capsys.readouterr()
    assert "run_failed" in result.err
    assert not list(tmp_path.glob("results/runs/*/summary.json"))
    assert main(args) == 0
    result = capsys.readouterr()
    summaries = [json.loads(line) for line in result.out.splitlines()]
    assert len(summaries) == 4
    assert route.call_count == 13
    for call in route.calls:
        assert call.request.headers["Authorization"] == "Bearer fake-token"
        body = json.loads(call.request.content)
        assert body["seed"] == 42
        assert body["temperature"] == 0
    assert {row["prompt"] for row in summaries} == {"zero-shot", "3-shot"}
    for item in summaries:
        assert item["count"] == 3
        root = tmp_path / "results" / "runs" / item["run_id"]
        rows = [json.loads(line) for line in (root / "predictions.jsonl").read_text().splitlines()]
        assert sum(row["correct"] for row in rows) / 3 == item["metrics"]["accuracy"]["value"]
    assert main(args) == 0
    assert route.call_count == 13
    assert capsys.readouterr().out == result.out


def test_cache_isolation_and_concurrent_deduplication(cache_path: Path) -> None:
    incoming = []

    def respond(request: httpx.Request) -> httpx.Response:
        incoming.append(json.loads(request.content))
        return answer("")

    async def verify() -> None:
        with ResponseCache(cache_path) as cache:
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
                endpoint = Endpoint("http://localhost:9000/v1")
                client = ModelClient(http, endpoint, cache, 4)
                config = GenerationConfig()
                assert (
                    await asyncio.gather(
                        *(client.complete("m", "prompt", config, 42) for _ in range(4))
                    )
                    == [""] * 4
                )
                assert len(incoming) == 1
                await client.complete("m", "prompt", config, 43)
                await client.complete("m2", "prompt", config, 42)
                await client.complete("m", "different", config, 42)
                await client.complete("m", "prompt", GenerationConfig(beam_search=True), 42)
                await ModelClient(
                    http, Endpoint(endpoint.url, namespace="updated"), cache, 1
                ).complete("m", "prompt", config, 42)
                assert len(incoming) == 6
                assert incoming[-2]["use_beam_search"] is True

    asyncio.run(verify())


@pytest.mark.parametrize("response", [{"wrong": "schema"}, {"choices": []}])
def test_malformed_completion_is_not_cached(cache_path: Path, response: dict) -> None:
    async def verify() -> None:
        with ResponseCache(cache_path) as cache:
            transport = httpx.MockTransport(lambda _: httpx.Response(200, json=response))
            async with httpx.AsyncClient(transport=transport) as http:
                client = ModelClient(http, Endpoint("https://mock.test/v1"), cache, 1)
                with pytest.raises(ValueError, match="invalid OpenAI"):
                    await client.complete("m", "prompt", GenerationConfig(), 1)
                assert cache.db.execute("SELECT COUNT(*) FROM responses").fetchone() == (0,)

    asyncio.run(verify())


def test_retry(cache_path: Path, respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(URL).mock(
        side_effect=[httpx.ConnectError("unavailable"), httpx.Response(503), answer("yes")]
    )

    async def verify() -> None:
        with ResponseCache(cache_path) as cache:
            async with httpx.AsyncClient() as http:
                client = ModelClient(http, Endpoint("http://localhost:9000/v1"), cache, 1)
                assert await client.complete("m", "p", GenerationConfig(), 42) == "yes"

    asyncio.run(verify())
    assert route.call_count == 3


def test_bootstrap_is_reproducible() -> None:
    observed = [True, False, True, False] * 10
    estimate = bootstrap(observed, 42)
    assert estimate == bootstrap(observed, 42)
    assert estimate["low"] < estimate["value"] == 0.5 < estimate["high"]
    assert bootstrap([True] * 3, 42) == {"value": 1.0, "low": 1.0, "high": 1.0}
    with pytest.raises(ValueError, match="observation"):
        bootstrap([], 0)


@pytest.mark.slow
def test_real_model(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    if not os.environ.get("EVALH_MODEL"):
        pytest.skip("set EVALH_MODEL to a local compact model")
    assert main(["run", "--task", "boolq", "--limit", "3", "--output", str(tmp_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["count"] == 3
    assert 0 <= summary["metrics"]["accuracy"]["value"] <= 1
