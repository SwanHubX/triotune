"""Execution, formal-equivalence, and evidence-supervision rewards."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from triotune.agentrl import EpisodeScore

from .grading import results_match
from .verieql import SQLVerifier, UnknownVerifier

try:
    from ..environment import DatabaseCatalog
except ImportError:  # Direct training script imports reward as a top-level package.
    from environment import DatabaseCatalog


_REQUIREMENT = re.compile(
    r"Requirement of external knowledge\s+\d+\s*\(", re.IGNORECASE
)
_VERIFICATION = re.compile(
    r"Verification of external knowledge\s+\d+\s*\(", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """Configure the two shaping penalties reported in the ReViSQL artifact."""

    non_equivalence_penalty: float = 0.2
    evidence_penalty: float = 0.1
    use_verieql: bool = True
    use_evidence_supervision: bool = True

    def __post_init__(self) -> None:
        for name in ("non_equivalence_penalty", "evidence_penalty"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric.")
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1].")
        for name in ("use_verieql", "use_evidence_supervision"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean.")


def _analysis_texts(episode) -> list[str]:
    """Extract trusted analysis fields from successfully parsed JSON turns."""

    values: list[str] = []
    for turn in episode.turns:
        try:
            payload = json.loads(turn.generation.text)
        except (TypeError, json.JSONDecodeError):
            values.append("")
            continue
        analysis = payload.get("analysis", "") if isinstance(payload, dict) else ""
        values.append(analysis if isinstance(analysis, str) else "")
    return values


def _knowledge_count(value: str) -> int:
    return sum(bool(item.strip().strip(";")) for item in value.split(";"))


def _last_token_penalty(length: int, value: float) -> tuple[float, ...]:
    if length < 1:
        return ()
    return (0.0,) * (length - 1) + (-value,)


class ReViSQLScorer:
    """Assign one auditable reward to a completed Text-to-SQL episode.

    Formal verification and evidence penalties are training-only. Evaluation
    reports ordinary execution accuracy, which keeps Arcwise metrics comparable
    to the benchmark and prevents reward shaping from changing the test target.
    """

    def __init__(
        self,
        catalog: DatabaseCatalog,
        *,
        config: RewardConfig | None = None,
        verifier: SQLVerifier | None = None,
    ) -> None:
        self.catalog = catalog
        self.config = config or RewardConfig()
        self.verifier = verifier or UnknownVerifier()

    async def score(self, row: dict[str, Any], episode) -> EpisodeScore:
        predicted_sql = (episode.final_text or "").strip()
        if not predicted_sql:
            return EpisodeScore(
                0.0,
                False,
                {"execution_match": 0.0, "prediction_executable": 0.0},
            )
        task_id = str(row["task_id"])
        predicted, expected = await asyncio.gather(
            asyncio.to_thread(self.catalog.execute, task_id, predicted_sql),
            asyncio.to_thread(self.catalog.execute, task_id, row["gold_sql"]),
        )
        matched = results_match(expected, predicted, str(row["grading_method"]))
        reward = float(matched)
        components = {
            "execution_match": float(matched),
            "prediction_executable": float(predicted.ok),
            "gold_executable": float(expected.ok),
            "verieql_non_equivalent": 0.0,
            "verieql_unknown": 0.0,
            "missing_requirement": 0.0,
            "missing_verification": 0.0,
        }

        if matched and self.config.use_verieql and not episode.is_eval:
            equivalent = await self.verifier.equivalent(
                Path(row["database_path"]), predicted_sql, row["gold_sql"]
            )
            if equivalent is False:
                reward -= self.config.non_equivalence_penalty
                components["verieql_non_equivalent"] = 1.0
            elif equivalent is None:
                components["verieql_unknown"] = 1.0

        process_rewards: dict[int, tuple[float, ...]] = {}
        if self.config.use_evidence_supervision and not episode.is_eval:
            count = _knowledge_count(str(row.get("external_knowledge", "")))
            if count:
                analyses = _analysis_texts(episode)
                has_requirement = any(
                    len(_REQUIREMENT.findall(text)) >= count for text in analyses[:2]
                )
                has_verification = bool(
                    analyses and len(_VERIFICATION.findall(analyses[-1])) >= count
                )
                if len(analyses) == 1:
                    # Match the artifact's soft rule for a direct one-turn answer:
                    # one correctly formatted block is sufficient.
                    if not has_requirement and not has_verification:
                        reward -= self.config.evidence_penalty
                        components["missing_requirement"] = 1.0
                        components["missing_verification"] = 1.0
                else:
                    if not has_requirement and len(episode.turns) >= 2:
                        turn = 1
                        process_rewards[turn] = _last_token_penalty(
                            len(episode.turns[turn].generation.tokens),
                            self.config.evidence_penalty,
                        )
                        components["missing_requirement"] = 1.0
                    if not has_verification:
                        reward -= self.config.evidence_penalty
                        components["missing_verification"] = 1.0

        return EpisodeScore(
            reward,
            matched,
            components,
            process_rewards=process_rewards,
        )
