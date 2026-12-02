import json
from pathlib import Path

import httpx
import pytest
import respx

from evalh.cli import main
from evalh.judge import Verdict, agreement, load_annotations


def test_judging(
    tmp_path: Path,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    annotations = [
        {
            "id": "1",
            "question": "Capital of France?",
            "reference": "Paris",
            "response": "It is Paris.",
            "human_correct": True,
        },
        {
            "id": "2",
            "question": "Capital of France?",
            "reference": "Paris",
            "response": "Rome",
            "human_correct": False,
        },
    ]
    path = tmp_path / "human.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in annotations), encoding="utf-8")
    monkeypatch.setenv("EVALH_JUDGE_MODEL", "judge")
    monkeypatch.setenv("EVALH_BASE_URL", "http://localhost:9000/v1")
    route = respx_mock.post("http://localhost:9000/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(200, json={"choices": [{"message": {"content": message}}]})
            for message in ("YES", "NO")
        ]
    )
    assert main(["judge", str(path), "--output", str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["agreement"]["value"] == report["cohens_kappa"] == 1
    assert route.call_count == 2
    assert (tmp_path / "judge" / report["run_id"] / "verdicts.jsonl").is_file()
    path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_annotations(path)


def test_missing_verdict_is_reported_as_disagreement() -> None:
    rows: list[Verdict] = [
        {"id": "a", "human_correct": False, "judge_correct": None, "response": "unknown"},
    ]
    estimate, kappa = agreement(rows, seed=42)
    assert estimate["value"] == 0 and kappa is None
