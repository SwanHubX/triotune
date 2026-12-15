"""Built-in exact-match evaluators and the narrow custom evaluator contract."""

from __future__ import annotations

import inspect
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from importlib import import_module
from typing import Any
from unicodedata import normalize


def normalize_text(value: str) -> str:
    """Normalize whitespace and case for text exact match."""
    if not isinstance(value, str):
        raise TypeError("Evaluator values must be strings.")
    return " ".join(value.strip().casefold().split())


def extract_gsm8k_answer(value: str) -> str | None:
    """Extract the final GSM8K answer and normalize it without float rounding."""
    if not isinstance(value, str):
        return None
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", value)
    if boxed:
        candidate = boxed[-1]
    elif "####" in value:
        candidate = value.rsplit("####", 1)[1].strip()
    else:
        candidate = value.strip().splitlines()[-1] if value.strip() else ""
    candidate = candidate.replace(",", "").strip().rstrip(".")
    number = re.search(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", candidate, re.IGNORECASE)
    if number:
        try:
            result = format(Decimal(number.group()).normalize(), "f")
            return result or "0"
        except InvalidOperation:
            return None
    return None


class ExactMatchEvaluator:
    """Score generated strings against a required dataset reference field."""

    version = "exact_match_v1"

    def __init__(self, rows, *, reference_key="reference", **_):
        self.reference_key = reference_key
        self.results = []
        for item in rows:
            reference = item.row.get(reference_key)
            if reference is None:
                reference = item.original.get(reference_key)
            if not isinstance(reference, str):
                raise ValueError(
                    f"{item.location} requires string evaluator field {reference_key!r}."
                )

    async def score(self, item, generations):
        reference = item.row.get(self.reference_key)
        if reference is None:
            reference = item.original[self.reference_key]
        expected = normalize_text(reference)
        scores = [
            {
                "exact_match": normalize_text(generation.text) == expected,
                "reference": reference,
                "prediction": generation.text,
            }
            for generation in generations
        ]
        self.results.append(scores)
        return scores

    def metrics(self):
        scores = [score["exact_match"] for row in self.results for score in row]
        return {
            "evaluator": self.version,
            "samples": len(self.results),
            "generations": len(scores),
            "accuracy": sum(scores) / max(1, len(scores)),
        }


class MultipleChoiceEvaluator:
    """Score generated option labels and report accuracy by subject."""

    version = "multiple_choice_v1"
    _answer = re.compile(r"(?:([A-Z])[.)]?|\(([A-Z])\)\.?)", re.IGNORECASE | re.ASCII)
    _explicit = re.compile(r"(?:final\s+)?answer\s*:\s*(.*)", re.IGNORECASE)

    def __init__(self, rows, *, reference_key="reference"):
        self.reference_key = reference_key
        self.subjects = {}
        for item in rows:
            reference = item.row.get(reference_key)
            if not isinstance(reference, str) or len(reference) != 1 or reference not in item.row.get("labels", "ABCD"):
                raise ValueError(f"{item.location}.{reference_key} requires a valid option label.")

    @classmethod
    def _extract(cls, text):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        explicit = [match[1] for line in lines if (match := cls._explicit.fullmatch(line))]
        answers = explicit or lines[-1:]
        matches = [cls._answer.fullmatch(answer) for answer in answers]
        if not matches or any(match is None for match in matches):
            return None
        labels = {(match[1] or match[2]).upper() for match in matches}
        return next(iter(labels)) if len(labels) == 1 else None

    def score(self, item, generations):
        reference = item.row[self.reference_key]
        subject = item.row["subject"]
        counts = self.subjects.setdefault(subject, dict(samples=0, generations=0, correct=0, parse_failures=0))
        counts["samples"] += 1
        scores = []
        for generation in generations:
            actual = self._extract(generation.text)
            if actual is not None and actual not in item.row.get("labels", "ABCD"):
                actual = None
            counts["generations"] += 1
            counts["correct"] += actual == reference
            counts["parse_failures"] += actual is None
            scores.append({
                "exact_match": actual == reference,
                "parsed": actual,
                "reference": reference,
                "prediction": generation.text,
                "subject": subject,
            })
        return scores

    def metrics(self):
        def with_accuracy(counts):
            return counts | {"accuracy": counts["correct"] / max(1, counts["generations"])}

        subjects = {subject: with_accuracy(counts) for subject, counts in self.subjects.items()}
        totals = {
            key: sum(counts[key] for counts in self.subjects.values())
            for key in ("samples", "generations", "correct", "parse_failures")
        }
        return {
            "evaluator": self.version,
            "protocol": "generative_option_accuracy",
            **with_accuracy(totals),
            "subjects": subjects,
            "subject_macro_accuracy": (
                sum(counts["accuracy"] for counts in subjects.values()) / max(1, len(subjects))
            ),
        }


class TruthfulQAMC1Evaluator(MultipleChoiceEvaluator):
    """Score generated selection of the single correct TruthfulQA MC1 answer."""

    version = "truthfulqa_mc1_generation_v1"

    def metrics(self):
        return super().metrics() | {"protocol": "truthfulqa_mc1_generated_option_accuracy"}


_FINAL_LINE = re.compile(r"(?:final\s+answer|answer|最终答案|答案)\s*:\s*(.*)", re.IGNORECASE)
_NUMBER = re.compile(r"[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?")


def _final_value(text, parse):
    lines = [line.strip() for line in normalize("NFKC", text).strip().splitlines() if line.strip()]
    explicit = [match[1] for line in lines if (match := _FINAL_LINE.fullmatch(line))]
    values = {parse(value) for value in explicit or lines[-1:]}
    return values.pop() if len(values) == 1 else None


def _number(text):
    value = text.strip().removesuffix(".").removesuffix("。")
    boxed = re.fullmatch(r"\\boxed\{([^{}]+)\}", value)
    if boxed:
        value = boxed[1].strip()
    if value.startswith("####"):
        value = value[4:].strip()
    parts = [part.strip() for part in value.split("/")]
    if len(parts) > 2 or any(len(part) > 128 or not _NUMBER.fullmatch(part) for part in parts):
        return None
    first = Fraction(Decimal(parts[0].replace(",", "")))
    if len(parts) == 1:
        return str(first)
    denominator = Fraction(Decimal(parts[1].replace(",", "")))
    return str(first / denominator) if denominator else None


class NumericEvaluator(MultipleChoiceEvaluator):
    """Score exact rational numbers and record errors by dataset group."""

    version = "numeric_v1"

    def __init__(self, rows, *, reference_key="reference"):
        self.reference_key = reference_key
        self.subjects = {}
        self.expected = {}
        for item in rows:
            reference = item.row.get(reference_key)
            if type(reference) not in (str, int, float):
                raise ValueError(f"{item.location}.{reference_key} requires a numeric answer.")
            expected = self._extract(str(reference))
            if expected is None:
                raise ValueError(f"{item.location}.{reference_key} requires a numeric answer.")
            self.expected[item.id] = expected

    @staticmethod
    def _extract(text):
        return _final_value(text, _number)

    def _score_item_answer(self, item, text):
        return self._score_answer(text, self.expected[item.id])

    def _score_answer(self, text, expected):
        actual = self._extract(text)
        return actual, actual is not None and self._compare(actual, expected)

    def _compare(self, actual, expected):
        return actual == expected

    def _serialize_answer(self, actual):
        return actual

    def score(self, item, generations):
        # Keep the original reference in the predictions.
        subject = item.row["subject"]
        counts = self.subjects.setdefault(subject, dict(samples=0, generations=0, correct=0, parse_failures=0))
        counts["samples"] += 1
        scores = []
        for generation in generations:
            actual, correct = self._score_item_answer(item, generation.text)
            counts["generations"] += 1
            counts["correct"] += correct
            counts["parse_failures"] += actual is None
            scores.append(dict(exact_match=correct, parsed=self._serialize_answer(actual), reference=item.row[self.reference_key],
                               prediction=generation.text, subject=subject))
        return scores

    def metrics(self):
        return super().metrics() | {"protocol": "exact_numeric_accuracy"}


class BooleanEvaluator(ExactMatchEvaluator):
    """Score boolean classifications against typed gold labels."""

    version = "boolean_v1"
    _labels = {"true": True, "yes": True, "是": True, "false": False, "no": False, "否": False}

    def __init__(self, rows, *, reference_key="reference"):
        self.reference_key = reference_key
        self.results = []
        for item in rows:
            if type(item.row.get(reference_key)) is not bool:
                raise ValueError(f"{item.location}.{reference_key} must be boolean.")

    @classmethod
    def _extract(cls, text):
        return _final_value(text, lambda value: cls._labels.get(value.strip().casefold().rstrip(".。")))

    def score(self, item, generations):
        reference = item.row[self.reference_key]
        scores = []
        for generation in generations:
            actual = self._extract(generation.text)
            scores.append(dict(exact_match=actual is reference, parsed=actual, reference=reference,
                               prediction=generation.text))
        self.results.append(scores)
        return scores

    def metrics(self):
        return super().metrics() | {
            "parse_failures": sum(score["parsed"] is None for row in self.results for score in row),
        }


class GSM8KEvaluator(ExactMatchEvaluator):
    """Score GSM8K numeric answers while recording unparseable generations."""

    version = "gsm8k_v1"

    def __init__(self, rows, *, reference_key="response", **kwargs):
        super().__init__(rows, reference_key=reference_key, **kwargs)
        self.parse_failures = 0

    async def score(self, item, generations):
        reference = item.row.get(self.reference_key)
        if reference is None:
            reference = item.original[self.reference_key]
        if not isinstance(reference, str):
            raise TypeError(f"{item.location}.{self.reference_key} must be a string.")
        expected = extract_gsm8k_answer(reference)
        if expected is None:
            raise ValueError(f"{item.location}.{self.reference_key} has no parseable answer.")
        scores = []
        for generation in generations:
            actual = extract_gsm8k_answer(generation.text)
            parsed = actual is not None
            self.parse_failures += int(not parsed)
            scores.append(
                {
                    "exact_match": parsed and actual == expected,
                    "parsed": actual,
                    "reference": reference,
                    "prediction": generation.text,
                }
            )
        self.results.append(scores)
        return scores

    def metrics(self):
        result = super().metrics()
        result["parse_failures"] = self.parse_failures
        return result


def build_evaluator(name: str, rows, *, settings: dict[str, Any] | None = None):
    """Create a built-in evaluator or validate the custom async scoring API."""
    settings = dict(settings or {})
    if name == "exact_match":
        return ExactMatchEvaluator(rows, **settings)
    if name == "gsm8k":
        return GSM8KEvaluator(rows, **settings)
    if name == "multiple_choice":
        return MultipleChoiceEvaluator(rows, **settings)
    if name == "truthfulqa_mc1":
        return TruthfulQAMC1Evaluator(rows, **settings)
    if name == "boolean":
        return BooleanEvaluator(rows, **settings)
    if name == "numeric":
        return NumericEvaluator(rows, **settings)
    if name == "code_execution":
        from .code_evaluator import CodeEvaluator

        return CodeEvaluator(rows, **settings)
    from .advanced_evaluators import ADVANCED_EVALUATORS

    if name in ADVANCED_EVALUATORS:
        return ADVANCED_EVALUATORS[name](rows, **settings)
    module, separator, symbol = name.partition(":")
    if not separator or not module or not symbol:
        raise ValueError("Custom evaluator must use module:callable syntax.")
    factory = getattr(import_module(module), symbol, None)
    if not callable(factory):
        raise TypeError(f"{name} must resolve to a callable.")
    signature = inspect.signature(factory)
    signature.bind(rows=rows, **settings)
    evaluator = factory(rows=rows, **settings)
    if inspect.isawaitable(evaluator):
        raise TypeError("Custom evaluator factories must be synchronous.")
    if not callable(getattr(evaluator, "score", None)) or not callable(
        getattr(evaluator, "metrics", None)
    ):
        raise TypeError("Custom evaluator must expose score() and metrics().")
    score_signature = inspect.signature(evaluator.score)
    score_signature.bind(None, None)
    return evaluator
