import io
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import respx

from evalh.cli import BUILTIN_TASKS
from evalh.tasks.data import HF_PARQUET
from evalh.tasks.registry import Registry


@pytest.fixture
def registry() -> Registry:
    return Registry(BUILTIN_TASKS)


@pytest.fixture
def mock_data(respx_mock: respx.MockRouter) -> None:
    records = [
        {"question": "Is it true?", "passage": "It is true.", "answer": True},
        {"question": "Is it false?", "passage": "It is true.", "answer": False},
        {"question": "Is it correct?", "passage": "It is correct.", "answer": True},
        {"question": "Is it right?", "passage": "It is correct.", "answer": True},
    ]
    base = "https://data.test"
    respx_mock.get(HF_PARQUET, params={"dataset": "google/boolq"}).mock(
        return_value=httpx.Response(
            200,
            json={
                "parquet_files": [
                    {"config": "default", "split": split, "url": f"{base}/{split}"}
                    for split in ("train", "validation")
                ]
            },
        )
    )
    for split in ("train", "validation"):
        buffer = io.BytesIO()
        rows = (
            records
            if split == "validation"
            else [{**row, "question": f"Training example: {row['question']}"} for row in records]
        )
        pq.write_table(pa.Table.from_pylist(rows), buffer)
        respx_mock.get(f"{base}/{split}").mock(
            return_value=httpx.Response(200, content=buffer.getvalue())
        )


@pytest.fixture
def cache_path(tmp_path: Path) -> Path:
    return tmp_path / "responses.sqlite3"
