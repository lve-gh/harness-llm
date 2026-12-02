import pytest

from evalh.extract import Extractor, numeric
from evalh.tasks.config import ExtractConfig
from evalh.tasks.registry import Registry


@pytest.mark.parametrize(
    ("task", "response", "expected"),
    [
        ("boolq", "YES.", "yes"),
        ("boolq", "The passage contradicts it. Final answer: **No**", "no"),
        ("boolq", "Unclear.", None),
        ("danetqa", "Ответ: Нет.", "no"),
        ("danetqa", "«Да», потому что ...", "yes"),
        ("arc_easy", "(B) photosynthesis", "B"),
        ("arc_easy", "Answer: **C**", "C"),
        ("arc_easy", "AB", None),
        ("arc_easy", "Dolphins swim.", None),
        ("parus", "2. Вариант", "2"),
        ("gsm8k", "The sum is 44. Answer: $3,000.", "3000"),
        ("gsm8k", r"Therefore \boxed{\frac{3}{4}}.", "3/4"),
        ("gsm8k", "#### −12.5%", "-1/8"),
        ("gsm8k", "1e2", "100"),
        ("gsm8k", "There are 30 or 45", None),
        ("gsm8k", "1/0", None),
    ],
)
def test_common_responses(
    registry: Registry, task: str, response: str, expected: str | None
) -> None:
    assert registry.get(task).extract(response) == expected


def test_generation_normalization() -> None:
    extract = Extractor("generation", ExtractConfig(aliases={"nyc": "New York City"}))
    assert extract("  ＮＹＣ  ") == "new york city"
    assert extract("Final answer: New    York City.") == "new york city"
    assert extract("") is None
    assert numeric(".25") == "1/4"


def test_regex_tries_last_match_and_falls_back() -> None:
    extract = Extractor("numeric", ExtractConfig(regex=(r"(?i)^number: (.+)$",)))
    assert extract("number: 2\nnumber: 3\nnumber: unknown") == "3"
