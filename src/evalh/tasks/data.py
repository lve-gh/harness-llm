import io
import json
import random
from pathlib import Path

import httpx
import pyarrow.parquet as pq

from evalh.io import fingerprint, json_text, write_atomic
from evalh.tasks.config import DatasetConfig
from evalh.tasks.registry import Row

HF_PARQUET = "https://datasets-server.huggingface.co/parquet"


class DatasetStore:
    def __init__(self, path: Path, client: httpx.Client) -> None:
        self.path = path
        self.client = client
        self.catalog: dict[str, list[dict[str, str]]] = {}
        self.rows: dict[tuple[str, str, str], list[Row]] = {}

    def load(self, spec: DatasetConfig, split: str) -> list[Row]:
        key = (spec.id, spec.subset, split)
        if key in self.rows:
            return self.rows[key]
        path = self.path / f"{fingerprint(key)}.json"
        if path.exists():
            return self.rows.setdefault(key, json.loads(path.read_text(encoding="utf-8")))
        if spec.id not in self.catalog:
            response = self.client.get(HF_PARQUET, params={"dataset": spec.id})
            response.raise_for_status()
            self.catalog[spec.id] = response.json()["parquet_files"]
        rows: list[Row] = []
        files = sorted(
            item["url"]
            for item in self.catalog[spec.id]
            if item["config"] == spec.subset and item["split"] == split
        )
        for url in files:
            response = self.client.get(url)
            response.raise_for_status()
            table = pq.read_table(io.BytesIO(response.content))  # type: ignore[no-untyped-call]
            rows.extend(table.to_pylist())
        if not rows:
            raise ValueError(f"no rows for {spec.id}/{spec.subset}/{split}")
        write_atomic(path, [json_text(rows)])
        self.rows[key] = rows
        return rows


def sample(rows: list[Row], limit: int, seed: int) -> list[tuple[int, Row]]:
    indices = sorted(random.Random(seed).sample(range(len(rows)), min(limit, len(rows))))
    return [(index, rows[index]) for index in indices]
