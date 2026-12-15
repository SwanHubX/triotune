"""Scoring protocols for the extended text benchmarks."""

import re
import string
from importlib.metadata import version

from .evaluators import ExactMatchEvaluator, MultipleChoiceEvaluator, NumericEvaluator, _final_value, _number


def last_boxed(text):
    start = text.rfind(r"\boxed{")
    if start < 0:
        return None
    start += len(r"\boxed{")
    depth = 1
    for end in range(start, len(text)):
        depth += (text[end] == "{") - (text[end] == "}")
        if depth == 0:
            return text[start:end]
    return None


class MathEvaluator(NumericEvaluator):
    version = "math_verify_equivalence_v1"

    def __init__(self, rows, *, reference_key="reference"):
        try:
            from math_verify import parse, verify
            from math_verify.errors import TimeoutException
        except ImportError as error:
            raise RuntimeError("Math benchmarks require math-verify[antlr4_13_2].") from error
        self.parse = parse
        self.verify = verify
        self.timeout_error = TimeoutException
        self.reference_key = reference_key
        self.subjects = {}
        self.expected = {}
        for item in rows:
            reference = self._extract(item.row[reference_key])
            if reference is None:
                raise ValueError(f"{item.location} has an unparseable math reference.")
            self.expected[item.id] = reference

    def _extract(self, text):
        if len(text) > 16384:
            return None
        boxed = last_boxed(text)
        if boxed is None:
            boxed = _final_value(text, lambda value: value.strip().strip("$"))
        if not boxed:
            return None
        return self.parse(r"\boxed{" + boxed + "}", fallback_mode="no_fallback",
                          extraction_mode="first_match", parsing_timeout=3) or None

    def _compare(self, actual, expected):
        return self.verify(expected, actual, timeout_seconds=3, raise_on_error=True)

    def score(self, item, generations):
        scores = super().score(item, generations)
        for score in scores:
            score["level"] = item.row.get("level")
        return scores

    def _score_answer(self, text, expected):
        try:
            return super()._score_answer(text, expected)
        except self.timeout_error:
            return None, False

    def _serialize_answer(self, actual):
        return [str(value) for value in actual] if actual is not None else None

    def metrics(self):
        return super().metrics() | {"protocol": "boxed_math_equivalence",
                                    "math_verify_version": version("math-verify")}


class NumericListEvaluator(NumericEvaluator):
    version = "asdiv_numeric_or_text_v1"

    @staticmethod
    def _extract(text):
        def parse(value):
            single = _number(value)
            if single is not None:
                return (single,)
            values = tuple(_number(part) for part in re.split(r"\s*(?:;|,\s+|\band\b)\s*", value))
            if all(part is not None for part in values):
                return values
            value = " ".join(value.casefold().rstrip(".").split())
            return (value,) if value else None

        return _final_value(text, parse)

    def _serialize_answer(self, actual):
        return list(actual) if actual is not None else None

    def metrics(self):
        return super().metrics() | {"protocol": "ordered_numeric_or_text_exact_match"}


def normalize_alias(text):
    words = text.lower().replace("_", " ").translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", words).split())


class AliasEvaluator(ExactMatchEvaluator):
    version = "triviaqa_alias_em_v1"

    def __init__(self, rows, *, reference_key="reference"):
        self.reference_key = reference_key
        self.results = []
        for item in rows:
            references = item.row.get(reference_key)
            if (not isinstance(references, list) or not references
                    or any(not isinstance(value, str) or not value.strip() for value in references)):
                raise ValueError(f"{item.location} requires non-empty reference strings.")

    def score(self, item, generations):
        references = item.row[self.reference_key]
        expected = {normalize_alias(reference) for reference in references}
        scores = []
        for generation in generations:
            actual = _final_value(generation.text, normalize_alias) or None
            scores.append(dict(exact_match=actual is not None and actual in expected,
                               reference=references, prediction=generation.text, parsed=actual))
        self.results.append(scores)
        return scores


class BBHEvaluator(NumericEvaluator):
    version = "bbh_generated_answer_v2"
    _boolean_tasks = {
        "boolean_expressions": {"true", "false"},
        "formal_fallacies": {"valid", "invalid"},
        **dict.fromkeys(("causal_judgement", "navigate", "sports_understanding", "web_of_lies"), {"yes", "no"}),
    }

    @staticmethod
    def _extract(text):
        def parse(value):
            value = value.strip().rstrip(".").strip()
            return " ".join(value.casefold().split()) or None

        return _final_value(text, parse)

    def _score_item_answer(self, item, text):
        subject, reference = item.row["subject"], item.row[self.reference_key]
        labels = self._boolean_tasks.get(subject)
        if labels is not None:
            actual = self._extract(text)
            actual = actual if actual in labels else None
            return actual, actual == self.expected[item.id]
        if re.fullmatch(r"\([A-Z]\)", reference):
            actual = MultipleChoiceEvaluator._extract(text)
            return actual, actual == reference[1]
        return super()._score_item_answer(item, text)

    def metrics(self):
        return super().metrics() | {"protocol": "bbh_final_answer_exact_match"}


class TableEvaluator(NumericEvaluator):
    version = "tabmwp_mixed_answer_v1"

    def __init__(self, rows, *, reference_key="reference"):
        super().__init__(rows, reference_key=reference_key)
        self.choice_ids = {item.id for item in rows if "labels" in item.row}

    @staticmethod
    def _extract(text):
        return _final_value(text, lambda value: _number(value) or " ".join(value.casefold().split()) or None)

    def _score_item_answer(self, item, text):
        if item.id in self.choice_ids:
            actual = MultipleChoiceEvaluator._extract(text)
            if actual not in set(item.row["labels"]):
                actual = None
            return actual, actual == item.row[self.reference_key]
        return super()._score_item_answer(item, text)

    def metrics(self):
        return super().metrics() | {"protocol": "tabmwp_option_or_normalized_exact_match"}


def drop_references(row, location):
    primary, validated = row.get("answer"), row.get("validated_answers")
    if isinstance(validated, dict):
        keys = ("number", "date", "spans")
        validated = [dict(zip(keys, values)) for values in zip(*(validated[k] for k in keys), strict=True)]
    if not isinstance(validated, list):
        raise ValueError(f"{location} requires validated DROP answers.")
    references = []
    for answer in (primary, *validated):
        if not isinstance(answer, dict):
            raise ValueError(f"{location} requires structured DROP answers.")
        if answer.get("number"):
            spans = [answer["number"]]
        elif answer.get("spans"):
            spans = answer["spans"]
        else:
            date = answer.get("date") or {}
            spans = [" ".join(date.get(key, "") for key in ("day", "month", "year")).strip()]
        if spans and spans[0].strip() and spans not in references:
            references.append(spans)
    if not references:
        raise ValueError(f"{location} has no valid DROP answer.")
    return references


class DropEvaluator(ExactMatchEvaluator):
    version = "drop_span_em_f1_v1"

    def __init__(self, rows, *, reference_key="reference"):
        self.reference_key = reference_key
        self.results = []
        try:
            from lm_eval.tasks.drop.utils import get_metrics
            from scipy.optimize import linear_sum_assignment  # noqa: F401
        except ImportError as error:
            raise RuntimeError("DROP requires lm-eval and scipy.") from error
        self.get_metrics = get_metrics

    def score(self, item, generations):
        references = item.row[self.reference_key]
        scores = []
        for generation in generations:
            spans = _final_value(generation.text, lambda value: tuple(part.strip() for part in value.split(";")))
            em, f1 = 0.0, 0.0
            if spans and all(spans) and len(spans) <= 128:
                for reference in references:
                    candidate_em, candidate_f1 = self.get_metrics(spans, reference)
                    em, f1 = max(em, candidate_em), max(f1, candidate_f1)
            scores.append(dict(exact_match=bool(em), f1=float(f1), reference=references, prediction=generation.text))
        self.results.append(scores)
        return scores

    def metrics(self):
        result = super().metrics()
        f1 = sum(score["f1"] for scores in self.results for score in scores)
        return result | {"em": result["accuracy"], "f1": f1 / max(1, result["generations"]),
                         "lm_eval_version": version("lm-eval")}


class IFEvalEvaluator(ExactMatchEvaluator):
    version = "ifeval_strict_loose_v1"

    def __init__(self, rows, *, reference_key="reference"):
        try:
            import nltk

            nltk.data.find("tokenizers/punkt_tab")
            from lm_eval.tasks.ifeval.instructions_registry import INSTRUCTION_DICT
            from lm_eval.tasks.ifeval.utils import process_results
        except ImportError as error:
            raise RuntimeError("IFEval requires lm-eval[ifeval].") from error
        except LookupError as error:
            raise RuntimeError("IFEval requires the NLTK punkt_tab resource.") from error
        self.process_results = process_results
        self.reference_key = reference_key
        self.results = []
        self.documents = {}
        for item in rows:
            ids, arguments = item.row.get(reference_key), item.row.get("rule_args")
            if (not isinstance(ids, list) or not ids or not isinstance(arguments, list)
                    or len(ids) != len(arguments) or any(not isinstance(args, dict) for args in arguments)
                    or any(not isinstance(rule, str) or rule not in INSTRUCTION_DICT for rule in ids)):
                raise ValueError(f"{item.location} requires supported IFEval constraints and arguments.")
            self.documents[item.id] = dict(key=item.original.get("key"), instruction_id_list=ids,
                                           prompt=item.prompt, kwargs=arguments)

    def score(self, item, generations):
        scores = [self.process_results(self.documents[item.id], [generation.text]) | {
            "prediction": generation.text, "reference": item.row[self.reference_key],
        } for generation in generations]
        self.results.append(scores)
        return scores

    def metrics(self):
        scores = [score for row in self.results for score in row]
        result = dict(evaluator=self.version, samples=len(self.results), generations=len(scores),
                      lm_eval_version=version("lm-eval"))
        for mode in ("strict", "loose"):
            prompt_key = f"prompt_level_{mode}_acc"
            instruction_key = f"inst_level_{mode}_acc"
            instructions = [value for score in scores for value in score[instruction_key]]
            result[prompt_key] = sum(score[prompt_key] for score in scores) / max(1, len(scores))
            result[instruction_key] = sum(instructions) / max(1, len(instructions))
        return result


ADVANCED_EVALUATORS = {
    "math_equivalence": MathEvaluator,
    "numeric_list": NumericListEvaluator,
    "table_answer": TableEvaluator,
    "qa_alias": AliasEvaluator,
    "bbh": BBHEvaluator,
    "drop": DropEvaluator,
    "ifeval": IFEvalEvaluator,
}
