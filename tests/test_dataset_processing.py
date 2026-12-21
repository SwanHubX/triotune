"""Unit coverage for the algorithm-neutral dataset preprocessing contract."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from triotune.dataset import (
    PreferenceExample,
    PromptExample,
    SupervisedExample,
    load_rows,
    prepare_preference,
    prepare_prompt,
    prepare_rows,
    prepare_sft,
)


class Tokenizer:
    eos_token_id = 255

    def encode(self, text: str, **_: object) -> list[int]:
        return [ord(char) for char in text]

    def decode(self, tokens: list[int], **_: object) -> str:
        return "".join(chr(token) for token in tokens)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool = False,
        return_assistant_tokens_mask: bool = False,
        **_: object,
    ) -> object:
        segments = [f"{message['role']}:{message['content']};" for message in messages]
        text = "".join(segments) + ("assistant:" if add_generation_prompt else "")
        if not tokenize:
            return text
        input_ids = self.encode(text)
        if not return_dict:
            return input_ids
        mask = [
            bit
            for message, segment in zip(messages, segments, strict=True)
            for bit in [int(message["role"] == "assistant")] * len(segment)
        ]
        if add_generation_prompt:
            mask.extend([0] * len("assistant:"))
        return {"input_ids": input_ids, "assistant_masks": mask}


class BoundaryMergingTokenizer(Tokenizer):
    """Simulate a BPE tokenizer that merges across a string concatenation."""

    def encode(self, text: str, **_: object) -> list[int]:
        return {"P": [1], "A": [2], "PA": [3]}[text]


class PromptProcessingTests(unittest.TestCase):
    def test_load_rows_reads_mapping_and_jsonl_sources(self):
        self.assertEqual(list(load_rows({"messages": "Q"})), [{"messages": "Q"}])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text('{"messages": "Q"}\n\n{"messages": "R"}\n')
            self.assertEqual(
                list(load_rows(path)),
                [{"messages": "Q"}, {"messages": "R"}],
            )

    def test_text_tokens_and_chat_share_one_result_type(self) -> None:
        tokenizer = Tokenizer()
        examples = [
            prepare_prompt({"messages": "Q"}, tokenizer),
            prepare_prompt({"messages": [81]}, tokenizer),
            prepare_prompt(
                {"messages": [{"role": "user", "content": "Q"}]}, tokenizer
            ),
        ]

        self.assertTrue(all(isinstance(example, PromptExample) for example in examples))
        self.assertEqual([example.input_ids for example in examples[:2]], [[81], [81]])
        self.assertEqual(examples[1].text, "Q")
        self.assertTrue(examples[2].text.endswith("assistant:"))

    def test_context_budget_reserves_completion_space(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_length"):
            prepare_prompt(
                {"messages": "AB"},
                Tokenizer(),
                max_length=2,
                min_completion_tokens=1,
            )


class ImageLoadingContextTests(unittest.TestCase):
    def row(self):
        return {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": "a.png"},
            {"type": "text", "text": "Q"},
        ]}]}

    def test_direct_jsonl_and_registry_resolve_the_same_paths(self):
        from triotune.dataset import load_registered_dataset

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text(json.dumps(self.row()) + "\n", encoding="utf-8")
            rows = load_rows(path, base_dir="/ignored/for/files")
            direct = list(rows)[0]
            registered = load_registered_dataset(str(path)).data[0]
            self.assertEqual(direct, registered)
            self.assertEqual(direct["messages"][0]["content"][0]["image"], str(Path(directory) / "a.png"))
            # Verify prepare dispatch receives the file context before rendering.
            # Model processor/token construction belongs to the next implementation stage.
            with patch("triotune.dataset.prepare.prepare_sft", return_value="prepared") as processor:
                self.assertEqual(prepare_rows(path, Tokenizer(), format="sft"), ["prepared"])
                self.assertEqual(processor.call_args.args[0], direct)

    def test_memory_context_preserves_replay_and_original_objects(self):
        source = [self.row()]
        original = copy.deepcopy(source)
        rows = load_rows(source, base_dir="/media")
        self.assertEqual(list(rows), list(rows))
        self.assertEqual(list(rows)[0]["messages"][0]["content"][0]["image"], "/media/a.png")
        iterator = load_rows(iter(source), base_dir="/media")
        self.assertEqual(len(list(iterator)), 1)
        self.assertEqual(list(iterator), [])
        self.assertEqual(source, original)
        with patch("triotune.dataset.prepare.prepare_prompt", return_value="prepared") as processor:
            prepare_rows(source, Tokenizer(), format="prompt", base_dir="/media")
            self.assertEqual(processor.call_args.args[0], list(rows)[0])
            self.assertNotIn("base_dir", processor.call_args.kwargs)
        with self.assertRaisesRegex(ValueError, r"Dataset row 0.messages\[0\].content\[0\].*base_dir"):
            list(load_rows(source))

    def test_jsonl_error_closes_handle_and_reports_line_and_block(self):
        import io

        invalid = {"messages": [{"role": "user", "content": [{"type": "image"}]}]}
        handle = io.StringIO("\n" + json.dumps(invalid))
        with patch("pathlib.Path.open", return_value=handle):
            with self.assertRaisesRegex(TypeError, r"rows.jsonl:2.messages\[0\].content\[0\]"):
                list(load_rows("/tmp/rows.jsonl"))
        self.assertTrue(handle.closed)


class SFTProcessingTests(unittest.TestCase):
    def test_prompt_completion_encodes_each_side_of_bpe_boundary_separately(self) -> None:
        example = prepare_sft(
            {"prompt": "P", "completion": "A"},
            BoundaryMergingTokenizer(),
            add_eos_token=False,
        )

        self.assertEqual(example.input_ids, [1, 2])
        self.assertEqual(example.labels, [-100, 2])

    def test_prompt_completion_builds_mask_and_pytrio_shift(self) -> None:
        example = prepare_sft(
            {"prompt": "PQ", "completion": "A"}, Tokenizer()
        )

        self.assertIsInstance(example, SupervisedExample)
        self.assertEqual(example.input_ids, [80, 81, 65, 255])
        self.assertEqual(example.labels, [-100, -100, 65, 255])
        self.assertEqual(example.loss_mask, [0, 0, 1, 1])
        self.assertEqual(example.model_input, [80, 81, 65])
        self.assertEqual(example.target_tokens, [-100, 65, 255])

    def test_pretokenized_loss_mask_is_normalized_to_labels(self) -> None:
        example = prepare_sft(
            {"input_ids": [10, 11, 12], "loss_mask": [0, 1, 1]}, Tokenizer()
        )

        self.assertEqual(example.labels, [-100, 11, 12])
        self.assertEqual(
            example.as_dict(),
            {
                "input_ids": [10, 11, 12],
                "labels": [-100, 11, 12],
                "loss_mask": [0, 1, 1],
            },
        )
        self.assertEqual(prepare_sft(example.as_dict(), Tokenizer()), example)

    def test_assistant_only_chat_uses_template_mask(self) -> None:
        example = prepare_sft(
            {
                "messages": [
                    {"role": "user", "content": "Q"},
                    {"role": "assistant", "content": "A"},
                ]
            },
            Tokenizer(),
            assistant_only_loss=True,
        )

        self.assertTrue(any(example.loss_mask))
        supervised = "".join(
            chr(token)
            for token, bit in zip(example.input_ids, example.loss_mask, strict=True)
            if bit
        )
        self.assertEqual(supervised, "assistant:A;")

    def test_invalid_or_fully_masked_rows_fail_early(self) -> None:
        rows = (
            {"input_ids": [1, 2], "loss_mask": [0]},
            {"input_ids": [1, 2], "loss_mask": [0, 2]},
            {"input_ids": [1, 2], "loss_mask": [0, 0]},
            {"input_ids": [1, 2], "labels": [-100, 2], "loss_mask": [1, 1]},
            {"input_ids": [1, -1], "labels": [-100, 1]},
            {"input_ids": [1, 2], "labels": [1, -2]},
        )
        for row in rows:
            with self.subTest(row=row), self.assertRaises((TypeError, ValueError)):
                prepare_sft(row, Tokenizer())

    def test_truncation_cannot_remove_all_completion_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "no next-token labels"):
            prepare_sft(
                {"prompt": "PQ", "completion": "A"},
                Tokenizer(),
                max_length=2,
            )


class PreferenceProcessingTests(unittest.TestCase):
    def test_preference_sequences_mask_the_shared_prompt(self) -> None:
        pair = prepare_preference(
            {"messages": "P", "chosen": "A", "rejected": [66, 255]},
            Tokenizer(),
            max_length=3,
        )

        self.assertIsInstance(pair, PreferenceExample)
        self.assertEqual((pair.prompt, pair.chosen, pair.rejected), ([80], [65, 255], [66, 255]))
        self.assertEqual(pair.chosen_loss_mask, [0, 1, 1])
        self.assertEqual(pair.sequence("chosen").target_tokens, [65, 255])

    def test_missing_empty_and_overlong_preferences_fail(self) -> None:
        rows = (
            {"messages": "P", "chosen": "A"},
            {"messages": "P", "chosen": "", "rejected": "B"},
            {"messages": "PP", "chosen": "AA", "rejected": "B"},
        )
        for row in rows:
            with self.subTest(row=row), self.assertRaises((KeyError, ValueError)):
                prepare_preference(row, Tokenizer(), max_length=3)

    def test_batch_dispatch_is_explicit_and_reports_row_index(self) -> None:
        rows = [{"messages": "P", "chosen": "A", "rejected": "B"}]
        prepared = prepare_rows(rows, Tokenizer(), format="preference")
        self.assertEqual(len(prepared), 1)
        with self.assertRaisesRegex(ValueError, "format"):
            prepare_rows(rows, Tokenizer(), format="auto")
        with self.assertRaisesRegex(KeyError, "Dataset row 0"):
            prepare_rows([{"messages": "P", "chosen": "A"}], Tokenizer(), format="preference")


if __name__ == "__main__":
    unittest.main()
