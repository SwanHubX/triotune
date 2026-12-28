"""OPSD prompt and dataset contract tests."""

import unittest

from triotune.api.cli_args import OPSDConfig
from triotune.trainer.opd.contracts import OPSDPrompt
from triotune.trainer.opd_trainer import prepare_opsd_prompt


class _Tokenizer:
    def encode(self, text, **kwargs):
        return [ord(char) for char in text]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        text = "".join(item["content"] for item in messages)
        if add_generation_prompt:
            text += " assistant"
        return self.encode(text) if tokenize else text


class OPSDDataTests(unittest.TestCase):
    def test_student_prompt_excludes_solution_and_teacher_prompt_includes_it(self):
        config = OPSDConfig(
            model={"name": "base"},
            student_prompt_template="Problem: {problem}",
            teacher_prompt_template="Problem: {problem}\nReference: {solution}",
        )
        prompt = prepare_opsd_prompt(
            {"problem": "2+2", "solution": "4"}, _Tokenizer(), config=config, row_index=0
        )
        self.assertIn("2+2", prompt.student_text)
        self.assertNotIn("4", prompt.student_text)
        self.assertIn("4", prompt.teacher_text)
        self.assertIsInstance(prompt, OPSDPrompt)

    def test_missing_or_empty_problem_and_solution_fail_early(self):
        config = OPSDConfig(model={"name": "base"})
        for row in ({"problem": "x"}, {"solution": "y"}, {"problem": " ", "solution": "y"}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                prepare_opsd_prompt(row, _Tokenizer(), config=config, row_index=0)
