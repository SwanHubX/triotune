"""Native text benchmark definitions and row adapters."""

import re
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


def math_row(row, location):
    answer = row.get("answer")
    if answer is None:
        from .advanced_evaluators import last_boxed

        answer = last_boxed(required_text(row, "solution", location))
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"{location} requires a final math answer.")
    return numeric_row(
        required_text(row, "problem", location) + "\nGive the final answer in a LaTeX box.",
        answer, row.get("subject", row.get("type", row.get("_eval_subset"))),
        identity=row.get("unique_id"),
    ) | {"level": row.get("level")}


def gsm8k_indic_row(row, location):
    original = row.get("original_answer")
    answer_key = "original_answer" if isinstance(original, str) and original.strip() else "answer"
    return numeric_row(required_text(row, "question", location),
                       required_text(row, answer_key, location), row["_eval_subset"])


def svamp_row(row, location):
    return numeric_row(required_text(row, "question", location), required_text(row, "result", location),
                       required_text(row, "problem_type", location), identity=row.get("id"))


def context_question(row, context, location):
    return required_text(row, context, location) + "\nQuestion: " + required_text(row, "question", location)


def asdiv_row(row, location):
    answer = re.sub(r"\s*\([^()]*\)", "", required_text(row, "answer", location)).strip()
    prompt = context_question(row, "body", location) + "\nGive only the answer. Omit units from numeric answers."
    return numeric_row(prompt, answer, required_text(row, "solution_type", location))


def tabmwp_row(row, location):
    prompt = context_question(row, "table", location)
    if row.get("table_title"):
        prompt = required_text(row, "table_title", location) + "\n" + prompt
    answer = required_text(row, "answer", location)
    options = row.get("choices")
    if options:
        if not isinstance(options, list) or options.count(answer) != 1:
            raise ValueError(f"{location}.answer must identify a unique table answer option.")
        return choice_row(prompt, options, options.index(answer), location,
                          subject="multiple_choice", identity=row.get("id"))
    return numeric_row(prompt + "\nGive only the answer.", answer, "free_text", identity=row.get("id"))


def indexed_choice(row, location):
    return choice_row(required_text(row, "question", location), row.get("choices"),
                      row.get("answer_index"), location, subject=row["_eval_subset"] or "default")


def hellaswag_row(row, location):
    label = row.get("label")
    answer = int(label) if label in ("0", "1", "2", "3") else label
    return choice_row(required_text(row, "ctx", location) + "\nSelect the most plausible continuation.",
                      row.get("endings"), answer, location,
                      subject=required_text(row, "activity_label", location), identity=row.get("ind"))


def winogrande_row(row, location):
    label = row.get("answer")
    answer = int(label) - 1 if label in ("1", "2") else None
    return choice_row(required_text(row, "sentence", location), [row.get("option1"), row.get("option2")],
                      answer, location, subject=row["_eval_subset"])


def race_row(row, location):
    # example_id identifies the article, which can contain several questions.
    return choice_row(context_question(row, "article", location), row.get("options"), row.get("answer"),
                      location, subject=row["_eval_subset"])


def logiqa_row(row, location):
    label = required_text(row, "label", location).strip().upper()
    return choice_row(context_question(row, "context", location), row.get("options"),
                      label, location, subject="logic")


def triviaqa_row(row, location):
    answer = row.get("answer")
    if not isinstance(answer, dict) or not isinstance(answer.get("aliases"), list):
        raise ValueError(f"{location}.answer requires a value and an alias list.")
    return dict(id=row.get("question_id"), prompt=required_text(row, "question", location) + "\nGive a short answer.",
                reference=[required_text(answer, "value", location), *answer["aliases"]])


def drop_row(row, location):
    from .advanced_evaluators import drop_references

    return dict(id=row.get("query_id"), reference=drop_references(row, location),
                prompt=context_question(row, "passage", location) +
                "\nGive only the answer. Separate multiple spans with a semicolon.")


def bbh_row(row, location):
    return dict(prompt=required_text(row, "input", location) + "\nGive only the final answer.",
                reference=required_text(row, "target", location), subject=row["_eval_subset"])


def ifeval_row(row, location):
    return dict(id=row.get("key"), prompt=required_text(row, "prompt", location),
                reference=row.get("instruction_id_list"), rule_args=row.get("kwargs"))


def humaneval_row(row, location):
    prefix = required_text(row, "prompt", location)
    entry = required_text(row, "entry_point", location)
    if not entry.isidentifier():
        raise ValueError(f"{location}.entry_point must be a Python identifier.")
    return dict(id=required_text(row, "task_id", location), prompt=prefix, code_prefix=prefix, entry_point=entry,
                reference=required_text(row, "test", location) + f"\ncheck({entry})\n")


def mbpp_row(row, location):
    tests = row.get("test_list")
    if not isinstance(tests, list) or not tests or any(not isinstance(test, str) or not test.strip() for test in tests):
        raise ValueError(f"{location}.test_list requires test statements.")
    setup = row.get("test_setup_code") or ""
    if not isinstance(setup, str):
        raise ValueError(f"{location}.test_setup_code must be text.")
    return dict(id=row.get("task_id"), prompt=required_text(row, "text", location) + "\nWrite the Python function.",
                code_setup=setup, reference="\n".join(tests))


def native(name, split, adapter, scorer, *, subset=None, subsets=(), example_split=None, default_subsets=(), revision=None):
    dataset = dict(source=f"hf::{name}", hub="huggingface", subset=subset, split=split, format="native")
    if revision is not None:
        dataset["revision"] = revision
    return TextBenchmark(
        dataset,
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


MATH_SUBSETS = tuple("algebra counting_and_probability geometry intermediate_algebra number_theory prealgebra precalculus".split())
INDIC_SUBSETS = ("en", *tuple("bn gu hi kn ml mr or pa ta te".split()))
INDIC_SUBSETS += tuple(f"{language}_roman" for language in INDIC_SUBSETS if language != "en")
BBH_SUBSETS = tuple("""
boolean_expressions causal_judgement date_understanding disambiguation_qa dyck_languages
formal_fallacies geometric_shapes hyperbaton logical_deduction_five_objects
logical_deduction_seven_objects logical_deduction_three_objects movie_recommendation
multistep_arithmetic_two navigate object_counting penguins_in_a_table reasoning_about_colored_objects
ruin_names salient_translation_error_detection snarks sports_understanding temporal_sequences
tracking_shuffled_objects_five_objects tracking_shuffled_objects_seven_objects
tracking_shuffled_objects_three_objects web_of_lies word_sorting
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
    "math_500": native("math_500", "test", math_row, "math_equivalence"),
    "competition_math": native("competition_math", "test", math_row, "math_equivalence",
                               subsets=MATH_SUBSETS, default_subsets=MATH_SUBSETS),
    "gsm8k_indic": native("gsm8k_indic", "test", gsm8k_indic_row, "numeric", subset="bn", subsets=INDIC_SUBSETS),
    "svamp": native("svamp", "test", svamp_row, "numeric", subset="default",
                    revision="1895931ce53425d46db1ffeb055d74ca1d912f17"),
    "asdiv": native("asdiv", "validation", asdiv_row, "numeric_list", subset="asdiv",
                    revision="8f95807222d87b4c688c3c22a6ba2801e1fa03e2"),
    "tabmwp": TextBenchmark(dict(source="tabmwp", hub="local", split="test", format="native"),
                           "table_answer", "reference", tabmwp_row, "tabmwp_v1"),
    "sciq": native("sciq", "test", indexed_choice, "multiple_choice"),
    "hellaswag": native("hellaswag", "validation", hellaswag_row, "multiple_choice"),
    "winogrande": native("winogrande", "validation", winogrande_row, "multiple_choice", subset="winogrande_xl"),
    "piqa": native("piqa", "validation", indexed_choice, "multiple_choice"),
    "commonsense_qa": native("commonsense_qa", "validation", indexed_choice, "multiple_choice"),
    "race": native("race", "test", race_row, "multiple_choice", subsets=("high", "middle"),
                   default_subsets=("high", "middle")),
    "logi_qa": native("logi_qa", "test", logiqa_row, "multiple_choice", subset="logiqa",
                       revision="6da0b4e3e0888504fa6d8224ccec27a95a2df66e"),
    "drop": native("drop", "validation", drop_row, "drop",
                   revision="619386fc7ffe6dace3cc6d3483c69b164ebf6bf3"),
    "bbh": native("bbh", "test", bbh_row, "bbh", subsets=BBH_SUBSETS, default_subsets=BBH_SUBSETS),
    "trivia_qa": native("trivia_qa", "validation", triviaqa_row, "qa_alias", subset="rc.nocontext"),
    "ifeval": native("ifeval", "train", ifeval_row, "ifeval"),
    "humaneval": native("humaneval", "test", humaneval_row, "code_execution"),
    "mbpp": native("mbpp", "test", mbpp_row, "code_execution", subset="full"),
}
BENCHMARK_NAMES = (*TEXT_BENCHMARKS, "webshop")
