import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from evalh.cli import main
from evalh.track import track


@pytest.mark.parametrize("backend", ["mlflow", "wandb"])
def test_tracker_logs_metrics_and_artifacts(
    backend: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["demo", "--output", str(tmp_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    directory = tmp_path / "runs" / summary["run_id"]
    service = MagicMock()
    monkeypatch.setitem(sys.modules, backend, service)
    if backend == "mlflow":
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking.test")
        track(backend, summary, directory)
        assert service.log_metrics.call_args.args[0]["accuracy.value"] == 1
        assert service.log_artifact.call_count == 2
    else:
        track(backend, summary, directory)
        run = service.init.return_value.__enter__.return_value
        assert run.log.call_args.args[0]["accuracy.value"] == 1
        assert service.Artifact.return_value.add_file.call_count == 2
        run.log_artifact.assert_called_once()
