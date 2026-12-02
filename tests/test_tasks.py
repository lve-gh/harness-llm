from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from evalh.runner.run import prepare
from evalh.tasks.config import DatasetConfig, MatrixConfig, TaskConfig
from evalh.tasks.data import DatasetStore, sample
from evalh.tasks.registry import Registry


@pytest.mark.usefixtures("mock_data")
def test_dataset_sampling_few_shot_and_disk_cache(tmp_path: Path, registry: Registry) -> None:
    task = registry.get("boolq")
    with httpx.Client() as client:
        store = DatasetStore(tmp_path, client)
        zero = prepare(store, task, "zero-shot", 3, 42)
        few = prepare(store, task, "3-shot", 3, 42)
        assert [row.id for row in zero.examples] == [row.id for row in few.examples]
        assert len(zero.examples) == 3
        assert len(store.rows) == 2
        assert few.examples[0].prompt.count("Training example") == 3
        assert "Training example" not in zero.examples[0].prompt
    with httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail("unexpected HTTP"))) as c:
        cached = prepare(DatasetStore(tmp_path, c), task, "3-shot", 3, 42)
        assert cached.examples == few.examples


def test_sample_is_deterministic_and_bounded() -> None:
    rows = [{"value": i} for i in range(10)]
    assert len(sample(rows, 100, 42)) == 10
    assert sample(rows, 3, 42) == sample(rows, 3, 42)
    assert sample(rows, 3, 42) != sample(rows, 3, 20)


def test_bad_configuration(tmp_path: Path, registry: Registry) -> None:
    with pytest.raises(ValidationError, match="splits must differ"):
        DatasetConfig(id="demo", split="test", few_shot_split="test")
    with pytest.raises(ValidationError, match="unique"):
        MatrixConfig(models=("one", "one"), tasks=("boolq",), prompts=("zero-shot",))
    with pytest.raises(ValidationError, match="labels"):
        TaskConfig(
            name="bad",
            type="multiple_choice",
            dataset=DatasetConfig(id="demo", split="test"),
            template="{{ question }}",
            answer="answer",
        )
    with pytest.raises(ValueError, match="unknown prompt"):
        registry.get("boolq").prompt_config("bad")
    with pytest.raises(ValueError, match="unknown task"):
        registry.get("bad")
    with pytest.raises(ValueError, match="no YAML tasks"):
        Registry(tmp_path)
    (tmp_path / "broken.yaml").write_text("bad: [}", encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken\.yaml"):
        Registry(tmp_path)


@pytest.mark.parametrize(
    ("task", "row", "expected"),
    [
        ("danetqa", {"label": 0, "passage": "текст", "question": "вопрос"}, "no"),
        (
            "parus",
            {"label": 1, "premise": "текст", "choice1": "a", "choice2": "b", "question": "effect"},
            "2",
        ),
        ("tiny_mmlu", {"answer": 2, "choices": ["a", "b", "c"], "question": "Q?"}, "C"),
        ("tiny_gsm8k", {"answer": "reasoning\n#### 1,250", "question": "Q?"}, "1250"),
    ],
)
def test_references(registry: Registry, task: str, row: dict, expected: str) -> None:
    assert registry.get(task).prepare("default", [(0, row)], [])[0].expected == expected
