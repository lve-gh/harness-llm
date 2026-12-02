import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from evalh.cli import main
from evalh.report import dashboard


def test_dashboard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert main(["demo", "--output", str(tmp_path)]) == 0
    runs = tmp_path / "runs"
    monkeypatch.setenv("EVALH_RUNS_DIR", str(runs))
    app = AppTest.from_file(str(dashboard.__file__), default_timeout=20).run()
    assert not app.exception
    assert app.subheader[0].value == "Лидерборд"
    assert app.caption[0].value == "Ошибок 0 из 3"
    predictions = next(runs.glob("*/predictions.jsonl"))
    rows = [json.loads(line) for line in predictions.read_text().splitlines()]
    rows[0]["correct"] = False
    predictions.write_text("".join(json.dumps(row) + "\n" for row in rows))
    app.run()
    assert not app.exception
    assert app.caption[0].value == "Ошибок 1 из 3"
