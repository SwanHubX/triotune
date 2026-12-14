"""Native text benchmark definitions and row adapters."""

from dataclasses import dataclass
from string import ascii_uppercase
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
    subsets: tuple[str, ...] = ()
    example_split: str | None = None
    default_subsets: tuple[str, ...] = ()


def required_text(row, key, location):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}.{key} must be non-empty text.")
    return value


def choice_row(question, choices, answer, location, *, subject, identity=None):
    if not isinstance(choices, (list, tuple)) or not 2 <= len(choices) <= 26 or any(
        not isinstance(choice, str) or not choice.strip() for choice in choices
    ):
        raise ValueError(f"{location}.choices must contain 2 to 26 non-empty options.")
    labels = ascii_uppercase[:len(choices)]
    if type(answer) is int and 0 <= answer < len(choices):
        answer = labels[answer]
    if not isinstance(answer, str) or len(answer) != 1 or answer not in labels:
        raise ValueError(f"{location}.answer must identify a valid choice.")
    options = "\n".join(f"{label}. {choice}" for label, choice in zip(labels, choices))
    return dict(id=identity, prompt=f"{question}\n{options}\nRespond with the letter of the correct answer.",
                reference=answer, subject=subject, labels=labels)


def math_qa_row(row, location):
    return choice_row(required_text(row, "question", location), row.get("choices"),
                      row.get("answer"), location, subject="math")


def ceval_row(row, location):
    return choice_row(required_text(row, "question", location), [row.get(key) for key in "ABCD"],
                      row.get("answer"), location, subject=row["_eval_subset"], identity=row.get("id"))


def cmmlu_row(row, location):
    choices = row.get("choices")
    answer = row.get("answer")
    if not isinstance(choices, list) or answer not in choices or choices.count(answer) != 1:
        raise ValueError(f"{location}.answer must identify a unique choice.")
    index = choices.index(answer)
    options = [required_text({"option": choice}, "option", location) for choice in choices]
    if len(options) != 4 or any(not value.startswith(f"({label}) ") for label, value in zip("ABCD", options)):
        raise ValueError(f"{location}.choices must be labeled A through D.")
    return choice_row(required_text(row, "question", location), [value[4:] for value in options],
                      index, location, subject=required_text(row, "category", location), identity=row.get("id"))


def arc_row(row, location):
    choices = row.get("choices")
    if not isinstance(choices, dict):
        raise ValueError(f"{location}.choices must contain text and labels.")
    labels, answers = choices.get("label"), choices.get("text")
    if not isinstance(labels, list) or not isinstance(answers, list) or len(labels) != len(answers):
        raise ValueError(f"{location}.choices has mismatched labels and text.")
    if len(set(labels)) != len(labels) or row.get("answerKey") not in labels:
        raise ValueError(f"{location}.answerKey must identify a unique choice.")
    return choice_row(required_text(row, "question", location), answers, labels.index(row["answerKey"]),
                      location, subject=row["_eval_subset"], identity=row.get("id"))


def boolq_row(row, location):
    passage = required_text(row, "passage", location)
    question = required_text(row, "question", location)
    if type(row.get("answer")) is not bool:
        raise ValueError(f"{location}.answer must be boolean.")
    return dict(prompt=f"{passage}\nQuestion: {question}\nRespond with yes or no.", reference=row["answer"])


def numeric_row(question, answer, subject, *, identity=None):
    return dict(id=identity, prompt=question, reference=answer, subject=subject)


def cmath_row(row, location):
    return numeric_row(required_text(row, "question", location) + "\n请给出最终数值答案。",
                       row.get("golden"), str(row.get("grade", "unknown")))


def mgsm_row(row, location):
    return numeric_row(required_text(row, "question", location), row.get("answer_number"), row["_eval_subset"])


def gsm_symbolic_row(row, location):
    identity = (row.get("id"), row.get("instance"))
    if any(type(value) not in (str, int) or not str(value).strip() for value in identity):
        raise ValueError(f"{location} requires id and instance.")
    adapted = numeric_row(required_text(row, "question", location), row.get("answer"),
                          str(row.get("original_id", row["id"])), identity=":".join(map(str, identity)))
    adapted["instance"] = row["instance"]
    return adapted


def mmlu_pro_row(row, location):
    return choice_row(required_text(row, "question", location), row.get("options"), row.get("answer_index"),
                      location, subject=required_text(row, "category", location), identity=row.get("question_id"))


def truthful_qa_row(row, location):
    targets = row.get("mc1_targets", {})
    if not isinstance(targets, dict):
        raise ValueError(f"{location}.mc1_targets must be a mapping.")
    labels, choices = targets.get("labels"), targets.get("choices")
    if (not isinstance(labels, list) or not isinstance(choices, list) or len(labels) != len(choices)
            or any(type(v) is not int or v not in (0, 1) for v in labels) or labels.count(1) != 1):
        raise ValueError(f"{location}.mc1_targets requires one correct option.")
    return choice_row(required_text(row, "question", location), choices, labels.index(1),
                      location, subject="mc1")


def native(name, split, adapter, scorer, *, subset=None, subsets=(), example_split=None, default_subsets=()):
    return TextBenchmark(
        dict(source=f"hf::{name}", hub="huggingface", subset=subset, split=split, format="native"),
        scorer, "reference", adapter, f"{name}_v1", subsets, example_split, default_subsets,
    )


MMLU_SUBJECTS = tuple("""
abstract_algebra all anatomy astronomy business_ethics clinical_knowledge
college_biology college_chemistry college_computer_science college_mathematics
college_medicine college_physics computer_security conceptual_physics econometrics
electrical_engineering elementary_mathematics formal_logic global_facts high_school_biology
high_school_chemistry high_school_computer_science high_school_european_history
high_school_geography high_school_government_and_politics high_school_macroeconomics
high_school_mathematics high_school_microeconomics high_school_physics high_school_psychology
high_school_statistics high_school_us_history high_school_world_history human_aging human_sexuality
international_law jurisprudence logical_fallacies machine_learning management marketing
medical_genetics miscellaneous moral_disputes moral_scenarios nutrition philosophy prehistory
professional_accounting professional_law professional_medicine professional_psychology
public_relations security_studies sociology us_foreign_policy virology world_religions
""".split())
CEVAL_SUBJECTS = tuple("""
accountant advanced_mathematics art_studies basic_medicine business_administration
chinese_language_and_literature civil_servant clinical_medicine college_chemistry
college_economics college_physics college_programming computer_architecture computer_network
discrete_mathematics education_science electrical_engineer environmental_impact_assessment_engineer
fire_engineer high_school_biology high_school_chemistry high_school_chinese high_school_geography
high_school_history high_school_mathematics high_school_physics high_school_politics
ideological_and_moral_cultivation law legal_professional logic mao_zedong_thought marxism
metrology_engineer middle_school_biology middle_school_chemistry middle_school_geography
middle_school_history middle_school_mathematics middle_school_physics middle_school_politics
modern_chinese_history operating_system physician plant_protection probability_and_statistics
professional_tour_guide sports_science tax_accountant teacher_qualification urban_and_rural_planner
veterinary_medicine
""".split())


TEXT_BENCHMARKS = {
    "gsm8k": TextBenchmark(
        dict(source="hf::gsm8k", hub="huggingface", subset="main", split="test", format="response"),
        "gsm8k", "response",
    ),
    "mmlu": TextBenchmark(
        dict(source="hf::mmlu", hub="huggingface", subset="all", split="test", format="native"),
        "multiple_choice", "reference", mmlu_row, "mmlu_zero_shot_v1", MMLU_SUBJECTS, "dev",
    ),
    "cmath": native("cmath", "test", cmath_row, "numeric"),
    "mgsm": native("mgsm", "test", mgsm_row, "numeric", subset="en",
                   subsets=("bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh"),
                   example_split="train"),
    "math_qa": native("math_qa", "test", math_qa_row, "multiple_choice"),
    "ceval": native("ceval", "val", ceval_row, "multiple_choice", subset="accountant",
                    subsets=CEVAL_SUBJECTS, example_split="dev", default_subsets=CEVAL_SUBJECTS),
    "cmmlu": native("cmmlu", "test", cmmlu_row, "multiple_choice"),
    "arc": native("arc", "test", arc_row, "multiple_choice", subset="ARC-Easy",
                  subsets=("ARC-Easy", "ARC-Challenge"), default_subsets=("ARC-Easy", "ARC-Challenge")),
    "boolq": native("boolq", "validation", boolq_row, "boolean"),
    "gsm_symbolic": native("gsm_symbolic", "test", gsm_symbolic_row, "numeric", subset="main",
                           subsets=("main", "p1", "p2")),
    "mmlu_pro": native("mmlu_pro", "test", mmlu_pro_row, "multiple_choice"),
    "truthful_qa": native("truthful_qa", "validation", truthful_qa_row, "truthfulqa_mc1",
                          subset="multiple_choice"),
}
BENCHMARK_NAMES = (*TEXT_BENCHMARKS, "webshop")
