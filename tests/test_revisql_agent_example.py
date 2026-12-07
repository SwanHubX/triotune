"""ReViSQL environment, reward, and one-update AgentRL smoke contracts."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

# Existing test clients intentionally live outside the installed package. Add
# that directory explicitly so this smoke test works both through discovery and
# through the documented module-qualified unittest command.
TESTS_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_ROOT))

from agent_test_support import AgentTokenizer
from test_ppo_family import TrainingClient

from examples.agent.revisql.checkpoint import BestCheckpointAgentTrainingLoop
from examples.agent.revisql.data import load_rows
from examples.agent.revisql.environment import (
    DatabaseCatalog,
    QueryResult,
    SQLActionParser,
    build_workflow,
)
from examples.agent.revisql.eval import self_consistency_accuracy
from examples.agent.revisql.reward import ReViSQLScorer, RewardConfig, results_match
from triotune import PPOConfig, PPOTrainer
from triotune.agentrl import (
    AgentConfig,
    AgentTrainingLoop,
    AgentTurn,
    EpisodeLimits,
    EpisodeResult,
    Generation,
)


class DefiniteNonEquivalentVerifier:
    """Deterministic verifier used to exercise the soft 0.2 penalty."""

    async def equivalent(self, database, predicted_sql, gold_sql):
        return False


def create_database(path: Path) -> None:
    """Create a tiny deterministic database with one valid aggregation task."""

    connection = sqlite3.connect(path)
    try:
        connection.execute("CREATE TABLE items (name TEXT NOT NULL)")
        connection.executemany(
            "INSERT INTO items(name) VALUES (?)", [("apple",), ("pear",)]
        )
        connection.commit()
    finally:
        connection.close()


def task_row(database: Path) -> dict:
    return {
        "task_id": "smoke:1",
        "messages": [
            {"role": "system", "content": "Return JSON actions."},
            {"role": "user", "content": "How many rows are in items?"},
        ],
        "question_id": "1",
        "data_source": "smoke",
        "db_id": "smoke",
        "database_path": str(database),
        "gold_sql": "SELECT COUNT(*) FROM items",
        "grading_method": "set",
        "external_knowledge": "row count refers to COUNT(*)",
    }


def generation(text: str, *, token_count: int = 3) -> Generation:
    return Generation(
        tuple(range(10, 10 + token_count)),
        (-1.0,) * token_count,
        text,
        output_tokens=token_count,
    )


class ReViSQLUnitTests(unittest.IsolatedAsyncioTestCase):
    async def test_best_checkpoint_reuses_checkpoint_saved_at_current_step(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = "trio://run/weights/ppo-step-00000020"
            save_checkpoint = AsyncMock()
            trainer = SimpleNamespace(
                state=SimpleNamespace(global_step=20, checkpoint_path=checkpoint),
                _checkpoint=SimpleNamespace(saved_step=20),
                save_checkpoint=save_checkpoint,
            )
            loop = BestCheckpointAgentTrainingLoop.__new__(
                BestCheckpointAgentTrainingLoop
            )
            loop.trainer = trainer
            loop.best_manifest = Path(directory) / "best_checkpoint.json"
            loop.best_accuracy = 0.75
            loop.best_checkpoint = None
            loop.best_step = None

            with patch.object(
                AgentTrainingLoop,
                "evaluate",
                new=AsyncMock(
                    return_value={"eval/agent/success_rate": 0.8}
                ),
            ):
                metrics = await loop.evaluate()

            save_checkpoint.assert_not_awaited()
            self.assertEqual(metrics["eval/agent/success_rate"], 0.8)
            self.assertEqual(loop.best_checkpoint, checkpoint)
            self.assertEqual(loop.best_step, 20)
            self.assertEqual(
                json.loads(loop.best_manifest.read_text(encoding="utf-8")),
                {
                    "checkpoint": checkpoint,
                    "global_step": 20,
                    "validation_accuracy": 0.8,
                },
            )

    async def test_arcwise_null_grading_method_uses_set_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "evaluation.parquet"
            source.touch()
            database = root / "databases" / "smoke" / "smoke.sqlite"
            database.parent.mkdir(parents=True)
            create_database(database)
            records = [
                {
                    "data_source": "arcwise-plat-sql",
                    "question_id": "sql_only_mod_1",
                    "db_id": "smoke",
                    "prompt": [
                        {"role": "system", "content": "source system"},
                        {"role": "user", "content": "Count the rows."},
                    ],
                    "reward_spec": {
                        "ground_truth": "SELECT COUNT(*) FROM items",
                        "method": None,
                    },
                }
            ]
            table = SimpleNamespace(to_pylist=lambda: records)

            with patch("examples.agent.revisql.data.pq.read_table", return_value=table):
                rows = load_rows(
                    source,
                    root / "databases",
                    splits=["arcwise-plat-sql"],
                )

            self.assertEqual(rows[0]["grading_method"], "set")

    async def test_reward_combines_execution_verification_and_process_penalties(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "smoke.sqlite"
            create_database(database)
            row = task_row(database)
            catalog = DatabaseCatalog({row["task_id"]: database})
            scorer = ReViSQLScorer(
                catalog,
                config=RewardConfig(),
                verifier=DefiniteNonEquivalentVerifier(),
            )
            turns = [
                AgentTurn(
                    (1,),
                    generation(
                        json.dumps(
                            {
                                "analysis": "inspect",
                                "tool_calls": [
                                    {
                                        "name": "execute_sql",
                                        "arguments": {
                                            "query": "SELECT COUNT(*) FROM items"
                                        },
                                    }
                                ],
                            }
                        )
                    ),
                ),
                AgentTurn(
                    (1,),
                    generation(
                        json.dumps(
                            {
                                "analysis": "finish",
                                "final": "SELECT COUNT(*) FROM items",
                            }
                        )
                    ),
                ),
            ]
            episode = EpisodeResult(
                "episode",
                "group",
                "snapshot",
                turns=turns,
                final_text="SELECT COUNT(*) FROM items",
                task_id=row["task_id"],
            )
            score = await scorer.score(row, episode)

            self.assertTrue(score.success)
            self.assertAlmostEqual(score.reward, 0.7)
            self.assertEqual(score.components["verieql_non_equivalent"], 1.0)
            self.assertEqual(score.components["missing_requirement"], 1.0)
            self.assertEqual(score.components["missing_verification"], 1.0)
            self.assertEqual(score.process_rewards[1], (0.0, 0.0, -0.1))

            # Evaluation deliberately reports pure execution correctness.
            episode.is_eval = True
            evaluation_score = await scorer.score(row, episode)
            self.assertEqual(evaluation_score.reward, 1.0)
            self.assertEqual(evaluation_score.process_rewards, {})

    async def test_database_is_read_only_and_result_modes_match_public_grader(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "smoke.sqlite"
            create_database(database)
            catalog = DatabaseCatalog({"smoke:1": database})

            self.assertTrue(catalog.execute("smoke:1", "SELECT * FROM items").ok)
            rejected = catalog.execute("smoke:1", "DELETE FROM items")
            self.assertFalse(rejected.ok)
            self.assertIn("Only SELECT", rejected.error)
            expected = QueryResult((("apple",), ("pear",)), ("name",))
            reversed_rows = QueryResult((("pear",), ("apple",)), ("name",))
            self.assertTrue(results_match(expected, reversed_rows, "set"))
            self.assertTrue(results_match(expected, reversed_rows, "multiset"))
            self.assertFalse(results_match(expected, reversed_rows, "list"))

    async def test_action_parser_requires_analysis_and_one_decision(self):
        parser = SQLActionParser()
        action = parser.parse(
            generation(
                json.dumps(
                    {
                        "analysis": "Verification of external knowledge 1 (x): ok",
                        "final": "SELECT 1",
                    }
                )
            )
        )
        self.assertEqual(action.final_text, "SELECT 1")
        with self.assertRaisesRegex(ValueError, "analysis"):
            parser.parse(generation(json.dumps({"final": "SELECT 1"})))

    async def test_self_consistency_votes_by_execution_result(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "smoke.sqlite"
            create_database(database)
            row = task_row(database)
            catalog = DatabaseCatalog({row["task_id"]: database})
            episodes = [
                EpisodeResult(
                    f"episode-{index}",
                    "group",
                    "snapshot",
                    final_text=(
                        "SELECT COUNT(*) FROM items"
                        if index < 3
                        else "SELECT name FROM items"
                    ),
                    task_id=row["task_id"],
                    sample_index=index,
                )
                for index in range(4)
            ]

            metrics = self_consistency_accuracy([row], episodes, catalog, seed=7)

            self.assertEqual(metrics["sc/evaluated_tasks"], 1.0)
            self.assertEqual(metrics["sc/accuracy"], 1.0)
            self.assertEqual(metrics["sc/no_valid_execution_rate"], 0.0)


class SQLSampler:
    """Produce one correct and one wrong two-turn trajectory from deterministic seeds."""

    def __init__(self, tokenizer, trace, version):
        self.tokenizer = tokenizer
        self.trace = trace
        self.version = version

    async def sample_async(self, *, prompt, num_samples, sampling_params):
        self.trace.append(f"sql_sample:{self.version}")
        rendered = self.tokenizer.decode(prompt.to_ints(), skip_special_tokens=True)
        if '"tool_results"' in rendered:
            sql = (
                "SELECT COUNT(*) FROM items"
                if "COUNT(*)" in rendered
                else "SELECT name FROM items"
            )
            payload = {
                "analysis": "Verification complete.",
                "final": sql,
            }
        else:
            # AgentRL reserves one contiguous seed range per candidate. Divide
            # by the two-turn episode budget so adjacent candidates alternate
            # between a correct and an incorrect query deterministically.
            correct = ((sampling_params.seed or 0) // 2) % 2 == 0
            sql = "SELECT COUNT(*) FROM items" if correct else "SELECT name FROM items"
            payload = {
                "analysis": "Inspect the candidate query.",
                "tool_calls": [{"name": "execute_sql", "arguments": {"query": sql}}],
            }
        tokens = self.tokenizer.encode(json.dumps(payload)) + [1]
        return SimpleNamespace(
            sequences=[
                SimpleNamespace(
                    tokens=tokens,
                    logprobs=[-1.0] * len(tokens),
                    stop_reason="stop",
                )
            ],
            input_tokens=len(prompt.to_ints()),
            output_tokens=len(tokens),
        )


class SQLTrainingClient(TrainingClient):
    def get_tokenizer(self):
        return AgentTokenizer()

    async def save_weights_and_get_sampling_client_async(self):
        sampler = SQLSampler(self.get_tokenizer(), self.trace, self.version)
        self.snapshots.append(sampler)
        return sampler


class ReViSQLTrainingSmokeTest(unittest.IsolatedAsyncioTestCase):
    async def test_cispo_and_grpo_updates_reach_the_optimizer(self):
        for algorithm, loss_type in (("cispo", "cispo"), ("grpo", "ppo")):
            with (
                self.subTest(algorithm=algorithm),
                tempfile.TemporaryDirectory() as directory,
            ):
                database = Path(directory) / "smoke.sqlite"
                create_database(database)
                row = task_row(database)
                client = SQLTrainingClient()
                config = PPOConfig.for_algorithm(
                    algorithm,
                    model={"name": "fake", "lora_rank": 2},
                    training={"batch_size": 1, "max_steps": 1, "seed": 0},
                    rollout={"num_generations": 2, "max_tokens": 512},
                    actor={"eps_clip": 0.2, "eps_clip_higher": 0.2},
                    evaluation={"before_train": False, "after_train": False},
                    reporting={"report_to": None},
                )
                trainer = PPOTrainer(
                    args=config,
                    training_client=client,
                    train_dataset=[row],
                )
                agent = AgentConfig(
                    limits=EpisodeLimits(
                        max_turns=2,
                        max_tokens_per_turn=256,
                        max_generated_tokens=512,
                        max_context_tokens=4096,
                    ),
                    max_concurrency=2,
                    on_system_failure="raise",
                )
                catalog = DatabaseCatalog({row["task_id"]: database})
                scorer = ReViSQLScorer(
                    catalog,
                    config=RewardConfig(
                        use_verieql=False,
                        use_evidence_supervision=False,
                    ),
                )
                workflow = build_workflow(
                    agent, client.get_tokenizer(), catalog, scorer
                )
                loop = AgentTrainingLoop(trainer, workflow, config=agent)

                with patch("triotune.agentrl.training.loop.tqdm"):
                    state = await loop.train()

                self.assertEqual(state.global_step, 1)
                self.assertEqual(state.optimizer_steps, 1)
                self.assertIn("submit:optim", client.trace)
                self.assertTrue(any(call[0] == "custom" for call in client.calls))
                rewards = {
                    trajectory.reward
                    for trajectory in loop.last_train_batch.trajectories
                }
                self.assertEqual(rewards, {0.0, 1.0})
                self.assertEqual(config.loss_type, loss_type)
                self.assertEqual(
                    (config.eps_clip, config.eps_clip_higher),
                    (0.2, 0.2),
                )


if __name__ == "__main__":
    unittest.main()
