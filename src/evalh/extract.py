import re
import unicodedata
from decimal import Decimal
from fractions import Fraction

from evalh.tasks.config import ExtractConfig, TaskKind

_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?|[+-]?\.\d+"
_TEX_FRACTION = re.compile(r"\\(?:d?frac)\{([^{}]+)\}\{([^{}]+)\}")
_BOXED = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_FINAL = re.compile(r"(?:final answer|answer|ответ|####)\s*[:=]?\s*(.+)", re.I)


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def numeric(text: str) -> str | None:
    value = _TEX_FRACTION.sub(r"\1/\2", text.strip())
    value = value.strip("$ ").replace("−", "-")
    number = rf"(?:{_NUMBER})"
    match = re.fullmatch(rf"({number})(?:\s*/\s*({number}))?\s*(%)?", value)
    if not match:
        return None
    try:
        result = Fraction(Decimal(match[1].replace(",", "")))
        if match[2]:
            result /= Fraction(Decimal(match[2].replace(",", "")))
        if match[3]:
            result /= 100
        return str(result)
    except (ArithmeticError, ValueError):
        return None


def canonical(text: str, kind: TaskKind, spec: ExtractConfig) -> str | None:
    if kind == "numeric":
        value = normalize(text.strip(" `*").rstrip(".!"))
        return numeric(spec.aliases.get(value, value))
    value = normalize(text.strip(" `*()[]{}").rstrip(".!").strip())
    aliases = {normalize(key): target for key, target in spec.aliases.items()}
    if value in aliases:
        value = normalize(aliases[value])
    if kind == "bool":
        return {
            "yes": "yes",
            "no": "no",
            "true": "yes",
            "false": "no",
            "да": "yes",
            "нет": "no",
            "1": "yes",
            "0": "no",
        }.get(value)
    if kind == "multiple_choice":
        labels = {normalize(label): label for label in spec.labels}
        return labels.get(value)
    return value or None


class Extractor:
    def __init__(self, kind: TaskKind, spec: ExtractConfig) -> None:
        self.kind = kind
        self.spec = spec
        self.patterns = tuple(re.compile(pattern, re.MULTILINE) for pattern in spec.regex)

    def __call__(self, text: str) -> str | None:
        cleaned = text.strip().replace("**", "")
        for pattern in (*self.patterns, _BOXED, _FINAL):
            matches = list(pattern.finditer(cleaned))
            for match in reversed(matches):
                candidate = match.group(1) if match.lastindex else match.group()
                if candidate is not None:
                    value = canonical(candidate, self.kind, self.spec)
                    if value is not None:
                        return value
        return canonical(cleaned, self.kind, self.spec)
