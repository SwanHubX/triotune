"""Native text benchmark definitions and row adapters."""

from dataclasses import dataclass
from typing import Callable


def mmlu_row(row: dict, location: str) -> dict:
    """Render a zero-shot prompt and retain the reference for scoring."""
    question, choices = row.get("question"), row.get("choices")
    subject, answer = row.get("subject"), row.get("answer")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"{location}.question must be non-empty text.")
    if (
        not isinstance(choices, (list, tuple)) or len(choices) != 4
        or any(not isinstance(choice, str) or not choice.strip() for choice in choices)
    ):
        raise ValueError(f"{location}.choices must contain four non-empty options.")
    if type(answer) is not int or not 0 <= answer < len(choices):
        raise ValueError(f"{location}.answer must be a valid zero-based choice index.")
    if not isinstance(subject, str) or not subject.strip():
        raise ValueError(f"{location}.subject must be non-empty text.")
    labels = "ABCD"
    options = "\n".join(f"{label}. {choice}" for label, choice in zip(labels, choices, strict=True))
    return {
        "id": row.get("id"),
        "prompt": f"{question}\n{options}\nRespond with the letter of the correct answer (A, B, C, or D).",
        "reference": labels[answer],
        "subject": subject,
    }


@dataclass(frozen=True)
class TextBenchmark:
    dataset: dict
    evaluator: str
    reference_key: str
    adapt_row: Callable[[dict, str], dict] | None = None
    prompt_version: str | None = None


TEXT_BENCHMARKS = {
    "gsm8k": TextBenchmark(
        dict(source="hf::gsm8k", hub="huggingface", subset="main", split="test", format="response"),
        "gsm8k", "response",
    ),
    "mmlu": TextBenchmark(
        dict(source="hf::mmlu", hub="huggingface", subset="all", split="test", format="native"),
        "multiple_choice", "reference", mmlu_row, "mmlu_zero_shot_v1",
    ),
}
BENCHMARK_NAMES = (*TEXT_BENCHMARKS, "webshop")
