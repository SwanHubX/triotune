"""PyTRIO 0.2.13 integration with a deterministic, local Actor substitute.

The installed SDK owns planning, payloads, event sequencing, futures and result
aggregation. Only Actor HTTP/model execution is replaced. The tiny differentiable
model and AdamW verify split invariance, not production Trainer numerics.
"""

import asyncio
import io
import unittest
from dataclasses import dataclass
from importlib.metadata import version
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytrio
from packaging.version import Version

from triotune.api.cli_args import PPOConfig, SFTConfig
from triotune.api.client_api import call, call_async
from triotune.api.loss_api import BuiltinPyTrioObjective, SupervisedLossInput
from triotune.trainer.dpo.datum import build_dpo_datum
from triotune.trainer.dpo.loss import DPOObjective
from triotune.trainer.opd.datum import build_opd_datum
from triotune.trainer.opd.loss import SampledReverseKLLoss
from triotune.trainer.ppo.actor import PPOActor
from triotune.trainer.ppo.advantages import prepare_advantages
from triotune.trainer.ppo.critic import PyTRIOCritic, critic_datums
from triotune.trainer.ppo.datum import batch_datums
from triotune.trainer.ppo.trajectory import Trajectory
from triotune.trainer.sft_trainer import SFTTrainer
from triotune.utils.checkpoint import TrainingCheckpoint
from triotune.utils.datums import causal_datum
from triotune.utils.updates import run_update, run_update_async

try:
    import torch
except ImportError:
    torch = None

SDK_SPLITTING = Version(version("pytrio")) >= Version("0.2.13")
if SDK_SPLITTING:
    from pytrio.client.training_batch import plan_training_batch
    from pytrio.errors.base import ValidationError
    from pytrio.model.limits import TrainingLimits
    from pytrio.protocol.actor.events.event import (
        EventAcceptedResponse,
        EventFailedResponse,
        EventStatus,
        EventSucceededResponse,
        EventType,
    )
    from pytrio.protocol.actor.events.tensor import WireTensorData
    from pytrio.protocol.actor.events.trainer.forward import TrainerForwardBackwardPayload
    from pytrio.transport.actor.training_run.coordinator import ActorTrainingRunCoordinator


def trajectories(*, agent=False):
    """Unequal lengths and prompt-group sizes, including a zero reward row."""
    rows = []
    for index, length in enumerate((2, 4, 3, 5, 2)):
        group = "pair" if index < 2 else f"group-{index}"
        mask = [True] * length
        if agent:
            mask[1] = False  # Tool/observation context must remain ignored.
        rows.append(Trajectory(
            prompt_tokens=[10, 11] if index < 2 else [10 + index, 11, 12],
            completion_tokens=list(range(30 + index, 30 + index + length)),
            logprobs=[-1.0] * length,
            reward=float(index - 2),
            group_id=group,
            loss_mask=mask,
            values=[0.0] * (length + 1),
            rollout_id=f"rollout-{index}" if agent else None,
            episode_id=f"episode-{index}" if agent else None,
            policy_version=0 if agent else None,
        ))
    return rows


def ppo_config(**kwargs):
    return PPOConfig(batch_size=5, reward_norm=None, adv_norm=None, **kwargs)


def opd_datums():
    return [
        build_opd_datum(
            [10 + index, 11], list(range(30, 30 + length)),
            [-1.0] * length, [0.0] + [(-1.0) ** index] * (length - 1),
        )
        for index, length in enumerate((2, 4, 3, 5, 2))
    ]


@dataclass
class BatchFixture:
    name: str
    data: list
    loss_fn: str


class _CustomOPDObjective:
    """User-supplied OPD objective evaluated once per whole logical batch."""

    def __init__(self):
        self.batch_sizes = []

    def loss(self, data, logprobs):
        self.batch_sizes.append(len(data))
        rows = []
        count = 0
        for datum, current in zip(data, logprobs, strict=True):
            fields = datum.loss_fn_inputs
            mask = current.new_tensor(fields["target_tokens"].data) != -100
            ratio = (current - current.new_tensor(fields["logprobs"].data)).exp()
            rows.append((-ratio * current.new_tensor(fields["advantages"].data))[mask])
            count += int(mask.sum())
        loss = torch.cat(rows).sum() / max(1, count)
        return loss, {"train/loss": loss.item()}

    def forward_backward(self, client, data):
        return call(client, "forward_backward_custom", data, self.loss)

    async def forward_backward_async(self, client, data):
        return await call_async(client, "forward_backward_custom", data, self.loss)


def batch_fixtures():
    batch = prepare_advantages(trajectories(), ppo_config())
    agent = prepare_advantages(trajectories(agent=True), ppo_config())
    return [
        BatchFixture("sft", [
            causal_datum([10 + i, 11] + list(range(30, 30 + n)),
                         [-100] + list(range(30, 30 + n)))
            for i, n in enumerate((2, 4, 3, 5, 2))
        ], "cross_entropy"),
        BatchFixture("dpo", [
            build_dpo_datum([10 + i, 11], list(range(30, 30 + n)))
            for i, n in enumerate((2, 4, 3, 5, 2, 3))
        ], "cross_entropy"),
        BatchFixture("opd", opd_datums(), "importance_sampling"),
        BatchFixture("ppo-custom", batch_datums(batch), "cross_entropy"),
        BatchFixture("ppo-native", batch_datums(batch, native=True), "ppo"),
        BatchFixture("agent-custom", batch_datums(agent), "cross_entropy"),
        BatchFixture("agent-native", batch_datums(agent, native=True), "ppo"),
        BatchFixture("critic", critic_datums(batch.trajectories, (1, 0)), "cross_entropy"),
    ]


class _Loop:
    """Keep SDK public sync/async entry points on the test's coordinator loop."""

    def __init__(self):
        self.loop = asyncio.get_running_loop()

    async def run_async(self, coroutine):
        return await coroutine

    def run_sync(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(timeout=10)


class _Tokenizer:
    eos_token_id = 255

    def encode(self, text, **kwargs):
        return [ord(char) for char in text]


class TrainingClientCreationDiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    async def test_sync_and_async_rank_rejections_keep_sdk_details_and_add_context(self):
        error = pytrio.PyTrioError(
            "rank is not supported", code="control.invalid_rank",
            details={"max_rank": 16},
        )
        checkpoint = TrainingCheckpoint(SFTConfig(), "sft", None, None, identity={})

        class Service:
            def create_lora_training_client(self, **kwargs):
                raise error

            async def create_lora_training_client_async(self, **kwargs):
                raise error

        kwargs = {"base_model": "org/model", "rank": 64, "seed": 1}
        with self.assertRaises(pytrio.PyTrioError) as caught:
            checkpoint.create_client(Service(), **kwargs)
        self.assertIs(caught.exception, error)
        self.assertEqual(caught.exception.code, "control.invalid_rank")
        self.assertEqual(caught.exception.details, {
            "max_rank": 16,
            "triotune_training_request": {
                "component": "actor", "model": "org/model", "rank": 64,
            },
        })
        with self.assertRaises(pytrio.PyTrioError) as caught:
            await checkpoint.create_client_async(Service(), component="critic", **kwargs)
        self.assertIs(caught.exception, error)
        self.assertEqual(caught.exception.details["max_rank"], 16)
        self.assertEqual(caught.exception.details["triotune_training_request"], {
            "component": "critic", "model": "org/model", "rank": 64,
        })


class _LocalActor:
    """Numerical test backend with independently delayable event responses.

    Losses consume the SDK's global totals. This intentionally small model
    checks equivalence across partitions without claiming remote loss parity.
    Event execution is ordered even when acknowledgements arrive out of order.
    """

    def __init__(self):
        self.actor = SimpleNamespace(actor_cuid="local-actor")
        self.parameter = torch.nn.Parameter(torch.tensor([0.2, -0.15, 0.1], dtype=torch.float64))
        self.optimizer = None
        self.events = []
        self.results = []
        self.gradients = []
        self.parameters = []
        self.responses = {}
        self.gates = {}
        self.submitted = asyncio.Event()
        self.fail_index = None
        self.bad_count_index = None

    async def schedule_renewal_if_needed(self):
        pass

    async def aclose(self):
        pass

    def forward(self, envelope):
        payload = TrainerForwardBackwardPayload.model_validate(envelope.payload)
        outputs, losses = [], []
        active_count = 0
        for datum in payload.data:
            tokens = [token for chunk in datum.model_input.chunks for token in chunk.tokens]
            labels = torch.tensor(datum.target_ids)
            active = labels != -100
            positions = torch.arange(1, len(tokens) + 1, dtype=torch.float64)
            features = torch.stack((
                torch.ones_like(positions),
                torch.tensor(tokens, dtype=torch.float64).cumsum(0) / 100,
                labels.clamp_min(0).double() / 50 + positions / 10,
            ), dim=1)
            logprobs = -torch.nn.functional.softplus(features @ self.parameter)
            logprobs = logprobs * active
            if payload.loss.type == "cross_entropy":
                weights = logprobs.new_tensor(datum.weights)
                token_losses = -logprobs * weights
                active_count += int((active & (weights != 0)).sum())
            else:
                advantages = logprobs.new_tensor(datum.advantages)
                ratio = (logprobs - logprobs.new_tensor(datum.logprobs)).exp()
                if payload.loss.type == "ppo":
                    config = payload.loss.config
                    clipped = ratio.clamp(config.get("clip_low_threshold", 0.8),
                                          config.get("clip_high_threshold", 1.2))
                    token_losses = -torch.minimum(ratio * advantages, clipped * advantages)
                elif payload.loss.type == "cispo":
                    cap = payload.loss.config["clip_high_threshold"]
                    token_losses = -ratio.clamp(0, cap).detach() * advantages * logprobs
                else:
                    token_losses = -ratio * advantages
                token_losses = token_losses * active
                active_count += int(active.sum())
            losses.append(token_losses.sum())
            outputs.append({"logprobs": WireTensorData.from_numpy(
                logprobs.detach().numpy().astype(np.float32)
            ).model_dump(mode="python")})
        loss = torch.stack(losses).sum()
        if envelope.type == EventType.TRAINER_FORWARD_BACKWARD:
            total = payload.gradient_accumulation
            denominator = (
                total.total_active_tokens
                if payload.loss.type == "cross_entropy"
                else total.total_advantage_tokens
            )
            denominator = max(1, denominator)
            (loss / denominator).backward()
        loss_sum = loss.detach().item()
        if envelope.metadata.index == self.bad_count_index:
            outputs.pop()
        return {"loss_fn_outputs": outputs, "metrics": {
            "loss_sum": loss_sum, "loss_mean": loss_sum / active_count if active_count else 0.0,
            "token_count": active_count,
        }}

    def optimize(self, envelope):
        params = envelope.payload["adam_params"]
        self.gradients.append(self.parameter.grad.detach().numpy().copy())
        if self.optimizer is None:
            self.optimizer = torch.optim.AdamW(
                [self.parameter], lr=params["learning_rate"],
                betas=(params["beta1"], params["beta2"]), eps=params["eps"],
                weight_decay=params["weight_decay"],
            )
        self.optimizer.param_groups[0]["lr"] = params["learning_rate"]
        norm = torch.nn.utils.clip_grad_norm_([self.parameter], params["grad_clip_norm"])
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.parameters.append(self.parameter.detach().numpy().copy())
        return {"metrics": {"grad_norm": norm.item()}}

    async def submit_event(self, envelope):
        self.events.append(envelope)
        self.submitted.set()
        common = dict(version=1, event_id=envelope.event_id, type=envelope.type)
        usage = dict(input_tokens=0, output_tokens=0, train_tokens=0)
        if envelope.metadata.index == self.fail_index:
            response = EventFailedResponse(
                **common, status=EventStatus.FAILED, usage=usage,
                error={"code": "test.chunk_failed", "message": "physical chunk failed"},
            )
        else:
            if envelope.type == EventType.TRAINER_OPTIMIZE_STEP:
                result = self.optimize(envelope)
            elif envelope.type == EventType.TRAINER_SAVE_STATE:
                result = {"checkpoint": {"uri": "trio://local/checkpoint", "size_bytes": 0}}
            else:
                result = self.forward(envelope)
            self.results.append(result)
            response = EventSucceededResponse(
                **common, status=EventStatus.SUCCEEDED, result=result, usage=usage,
            )
        self.responses[envelope.event_id] = (envelope, response)
        if envelope.metadata.index in self.gates:
            return EventAcceptedResponse(**common, status=EventStatus.ACCEPTED)
        return response

    async def get_event(self, event_id):
        envelope, response = self.responses[event_id]
        await self.gates[envelope.metadata.index].wait()
        return response


@unittest.skipUnless(SDK_SPLITTING and torch is not None, "requires PyTRIO >=0.2.13 and torch")
class TrainingSplittingTests(unittest.IsolatedAsyncioTestCase):
    def client(self, limits=None):
        actor = _LocalActor()
        coordinator = ActorTrainingRunCoordinator(
            actor_client=actor, training_run_cuid="local-run", max_in_flight_events=100,
        )
        self.addAsyncCleanup(coordinator.aclose)
        client = object.__new__(pytrio.TrainingClient)
        client.model_id = "test-model"
        client._limits = limits or TrainingLimits(None, None, None)
        client._coordinator = coordinator
        client._event_loop = _Loop()
        client._tokenizer_vocab_size = 256
        client.get_tokenizer = lambda: _Tokenizer()
        return client, actor

    async def wait_for_events(self, actor, count):
        async def wait():
            while len(actor.events) < count:
                actor.submitted.clear()
                await actor.submitted.wait()
        try:
            await asyncio.wait_for(wait(), timeout=10)
        except TimeoutError:
            raise AssertionError([(event.type, event.metadata.step) for event in actor.events])

    async def test_all_objectives_plan_limits_totals_order_and_tail(self):
        for fixture in batch_fixtures():
            lengths = [len(datum.model_input) for datum in fixture.data]
            targets = [datum.loss_fn_inputs["target_tokens"].data for datum in fixture.data]
            expected_active = sum(label != -100 for row in targets for label in row)
            expected_advantage = 0
            if fixture.loss_fn != "cross_entropy":
                expected_advantage = sum(
                    label != -100 and advantage != 0
                    for datum, labels in zip(fixture.data, targets)
                    for label, advantage in zip(labels, datum.loss_fn_inputs["advantages"].data)
                )
            cases = {
                "unlimited": TrainingLimits(None, None, None),
                "samples": TrainingLimits(2, None, None),
                "tokens": TrainingLimits(None, max(lengths), None),
                "exact": TrainingLimits(len(lengths), sum(lengths), max(lengths)),
                "combined": TrainingLimits(2, max(lengths) + min(lengths), max(lengths)),
            }
            for name, limits in cases.items():
                with self.subTest(algorithm=fixture.name, limits=name):
                    client, actor = self.client(limits)
                    result = await BuiltinPyTrioObjective(fixture.loss_fn).forward_backward_async(
                        client, fixture.data,
                    )
                    plan = plan_training_batch(fixture.data, loss_fn=fixture.loss_fn,
                                               auto_shift=False, limits=limits, tokenizer_vocab_size=256)
                    self.assertEqual(plan.totals.total_samples, len(lengths))
                    self.assertEqual(plan.totals.total_active_tokens, expected_active)
                    self.assertEqual(plan.totals.total_advantage_tokens, expected_advantage)
                    self.assertEqual(len(actor.events), len(plan.chunks))
                    if name in ("unlimited", "exact"):
                        self.assertEqual(len(actor.events), 1)
                    if name in ("samples", "tokens", "combined"):
                        self.assertGreater(len(actor.events), 1)
                    if name == "samples":
                        self.assertEqual([len(e.payload["data"]) for e in actor.events],
                                         [2] * (len(lengths) // 2) + [1] * (len(lengths) % 2))
                    self.assertEqual([e.metadata.step for e in actor.events], [0] * len(actor.events))
                    self.assertEqual([e.metadata.index for e in actor.events],
                                     list(range(1, len(actor.events) + 1)))
                    flat = [row for e in actor.events for row in e.payload["data"]]
                    self.assertEqual([row["target_ids"] for row in flat], targets)
                    self.assertEqual([row["model_input"]["chunks"][0]["tokens"] for row in flat],
                                     [datum.model_input.to_ints() for datum in fixture.data])
                    for event in actor.events:
                        self.assertEqual(event.payload["gradient_accumulation"], {
                            "total_samples": len(lengths), "total_active_tokens": expected_active,
                            "total_advantage_tokens": expected_advantage,
                        })
                        self.assertFalse(event.payload["auto_shift"])
                        if limits.max_batch_size:
                            self.assertLessEqual(len(event.payload["data"]), limits.max_batch_size)
                        if limits.max_tokens_per_request:
                            self.assertLessEqual(sum(len(row["target_ids"]) for row in event.payload["data"]),
                                                 limits.max_tokens_per_request)
                    self.assertEqual(len(result.loss_fn_outputs), len(fixture.data))
                    # Compare each row with its own unsplit request to catch a permutation.
                    for datum, output in zip(fixture.data, result.loss_fn_outputs):
                        single, _ = self.client()
                        reference = await BuiltinPyTrioObjective(fixture.loss_fn).forward_backward_async(single, [datum])
                        self.assertEqual(output["logprobs"].data, reference.loss_fn_outputs[0]["logprobs"].data)
                    self.assertEqual(result.metrics["token_count"], expected_active)
                    self.assertAlmostEqual(result.metrics["loss_sum"],
                                           sum(r["metrics"]["loss_sum"] for r in actor.results))
                    self.assertAlmostEqual(result.metrics["loss_mean"],
                                           result.metrics["loss_sum"] / expected_active)
                    self.assertEqual(len(actor.gradients), 0)

    async def test_oversized_late_sample_is_structured_and_atomic(self):
        for fixture in batch_fixtures():
            longest = max(fixture.data, key=lambda datum: len(datum.model_input))
            shortest = min(fixture.data, key=lambda datum: len(datum.model_input))
            length = len(longest.model_input)
            for limits, code, field in (
                (TrainingLimits(1, None, length - 1), "validation.training_sample_too_long", "max_seq_len"),
                (TrainingLimits(1, length - 1, None), "validation.training_sample_too_large", "max_tokens_per_request"),
            ):
                with self.subTest(algorithm=fixture.name, code=code):
                    client, actor = self.client(limits)
                    with self.assertRaises(ValidationError) as caught:
                        await run_update_async(client, BuiltinPyTrioObjective(fixture.loss_fn),
                                               [shortest, longest], pytrio.AdamParams(learning_rate=0.01))
                    self.assertEqual(caught.exception.code, code)
                    self.assertEqual(caught.exception.details["sample_index"], 1)
                    self.assertEqual(caught.exception.details[field], length - 1)
                    self.assertIn(field, str(caught.exception))
                    self.assertEqual(actor.events, [])
                    self.assertEqual(len(longest.model_input), length)

    async def test_zero_normalization_totals_remain_finite_after_splitting(self):
        ignored = [
            SupervisedLossInput(
                model_tokens=list(range(10, 10 + length)),
                target_tokens=[-100] * length,
            ).to_datum()
            for length in (2, 4, 3)
        ]
        zero_weights = [
            SupervisedLossInput(
                model_tokens=list(range(10, 10 + length)),
                target_tokens=list(range(20, 20 + length)),
                weights=[0.0] * length,
            ).to_datum()
            for length in (2, 4, 3)
        ]
        zero_advantages = [
            build_opd_datum([10, 11], list(range(20, 20 + length)),
                            [-1.0] * length, [0.0] * length)
            for length in (2, 4, 3)
        ]
        for data, loss_fn, active_tokens in (
            (ignored, "cross_entropy", 0),
            (zero_weights, "cross_entropy", 0),
            (zero_advantages, "importance_sampling", 9),
            (zero_advantages, "ppo", 9),
        ):
            with self.subTest(loss_fn=loss_fn, active_tokens=active_tokens):
                runs = []
                for limits in (None, TrainingLimits(2, None, None)):
                    client, actor = self.client(limits)
                    update = await run_update_async(
                        client, BuiltinPyTrioObjective(loss_fn), data,
                        pytrio.AdamParams(learning_rate=0.01, weight_decay=0.0),
                    )
                    self.assertEqual(update.forward.metrics, {
                        "loss_sum": 0.0, "loss_mean": 0.0, "token_count": active_tokens,
                    })
                    self.assertEqual(len(update.forward.loss_fn_outputs), len(data))
                    for event in actor.events[:-1]:
                        self.assertEqual(event.payload["gradient_accumulation"], {
                            "total_samples": 3,
                            "total_active_tokens": active_tokens,
                            "total_advantage_tokens": 0,
                        })
                    self.assertEqual(len(actor.gradients), 1)
                    np.testing.assert_array_equal(actor.gradients[0], np.zeros(3))
                    np.testing.assert_allclose(actor.parameters[0], [0.2, -0.15, 0.1])
                    runs.append(update.forward)
                self.assertEqual(runs[0], runs[1])

    async def test_builtin_and_dpo_updates_match_across_splits(self):
        fixtures = batch_fixtures()
        objectives = [
            (fixtures[0], BuiltinPyTrioObjective("cross_entropy")),
            (fixtures[1], DPOObjective([-2.0, -3.0, -1.5, -4.0, -2.5, -1.0], 0.2)),
            (fixtures[2], SampledReverseKLLoss(importance_ratio_cap=None).objective),
            (fixtures[2], SampledReverseKLLoss().objective),
            (fixtures[2], SampledReverseKLLoss(objective=_CustomOPDObjective()).objective),
        ]
        for fixture, objective in objectives:
            for synchronous in (False, True):
                with self.subTest(algorithm=fixture.name, objective=str(objective), sync=synchronous):
                    runs = []
                    for limits in (None, TrainingLimits(3, None, None),
                                   TrainingLimits(None, max(len(d.model_input) for d in fixture.data), None)):
                        client, actor = self.client(limits)
                        params = pytrio.AdamParams(learning_rate=0.01)
                        if synchronous:
                            update = await asyncio.to_thread(run_update, client, objective, fixture.data, params)
                        else:
                            update = await run_update_async(client, objective, fixture.data, params)
                        self.assertEqual(len(actor.gradients), 1)
                        self.assertEqual(actor.events[-1].type, EventType.TRAINER_OPTIMIZE_STEP)
                        self.assertEqual(actor.events[-1].metadata.step, 1)
                        self.assertEqual(actor.optimizer.state[actor.parameter]["step"].item(), 1)
                        runs.append((actor, update.forward))
                    if isinstance(objective, _CustomOPDObjective):
                        self.assertEqual(objective.batch_sizes[-3:], [len(fixture.data)] * 3)
                    baseline, reference = runs[0]
                    for actor, result in runs[1:]:
                        np.testing.assert_allclose(actor.gradients, baseline.gradients, atol=1e-8, rtol=1e-6)
                        np.testing.assert_allclose(actor.parameters, baseline.parameters, atol=1e-9)
                        self.assertEqual(result.loss_fn_outputs, reference.loss_fn_outputs)
                        self.assertEqual(set(result.metrics), set(reference.metrics))
                        for key in result.metrics:
                            self.assertAlmostEqual(result.metrics[key], reference.metrics[key], places=6)
                    if fixture.name == "dpo":
                        # A limit of three physically separates the second preference pair.
                        forward = [e for e in runs[1][0].events if e.type == EventType.TRAINER_FORWARD]
                        self.assertEqual([len(e.payload["data"]) for e in forward], [3, 3])

    async def test_ppo_agent_actor_and_critic_keep_algorithm_minibatches(self):
        for agent in (False, True):
            for backend in ("custom", "native"):
                for count in (1, 3):
                    with self.subTest(agent=agent, backend=backend, minibatches=count):
                        config = ppo_config(loss_backend=backend, ppo_n_minibatches=count,
                                            update_epochs=2, critic_update_epochs=2)
                        batch = prepare_advantages(trajectories(agent=agent), config)
                        records = []
                        for limits in (None, TrainingLimits(3, None, None), TrainingLimits(1, 8, 8)):
                            actor_client, actor_model = self.client(limits)
                            critic_client, critic_model = self.client(limits)
                            actor = PPOActor(actor_client, config)
                            critic = PyTRIOCritic(critic_client, config, (1, 0))
                            metrics = await actor.update(batch)
                            critic_metrics = await critic.update(batch.trajectories, batch.returns, batch.masks)
                            expected_steps = 2 * count
                            self.assertEqual(actor.optimizer_steps, expected_steps)
                            self.assertEqual(critic.optimizer_steps, expected_steps)
                            for model in (actor_model, critic_model):
                                self.assertEqual(len(model.gradients), expected_steps)
                                self.assertEqual(model.optimizer.state[model.parameter]["step"].item(), expected_steps)
                                optim = [e for e in model.events if e.type == EventType.TRAINER_OPTIMIZE_STEP]
                                self.assertEqual([e.metadata.step for e in optim], list(range(1, expected_steps + 1)))
                            records.append((actor_model, critic_model, metrics, critic_metrics))
                        for record in records[1:]:
                            for model, reference in zip(record[:2], records[0][:2]):
                                np.testing.assert_allclose(model.gradients, reference.gradients, atol=1e-7, rtol=1e-5)
                                np.testing.assert_allclose(model.parameters, reference.parameters, atol=1e-8)
                            # Wall-clock and measured gradient norms are outside loss aggregation.
                            for metrics, reference in zip(record[2:], records[0][2:]):
                                for key in reference:
                                    if not key.startswith("time/") and "grad_norm" not in key:
                                        self.assertAlmostEqual(metrics[key], reference[key], places=5, msg=key)

    async def test_physical_results_complete_out_of_order(self):
        data = batch_fixtures()[0].data
        client, actor = self.client(TrainingLimits(2, None, None))
        actor.gates = {index: asyncio.Event() for index in (1, 2, 3)}
        future = await client.forward_backward_async(data)
        await self.wait_for_events(actor, 3)
        actor.gates[3].set()
        actor.gates[2].set()
        await asyncio.sleep(0)
        self.assertFalse(future.done())
        actor.gates[1].set()
        result = await asyncio.wait_for(future, 10)
        reference_client, _ = self.client()
        reference = await BuiltinPyTrioObjective("cross_entropy").forward_backward_async(reference_client, data)
        self.assertEqual(result.loss_fn_outputs, reference.loss_fn_outputs)
        self.assertEqual(result.metrics["token_count"], reference.metrics["token_count"])

    async def test_failed_or_malformed_chunk_prevents_optimizer(self):
        for objective in (BuiltinPyTrioObjective("cross_entropy"), DPOObjective([-2.0] * 6, 0.1)):
            for failure in ("fail_index", "bad_count_index"):
                with self.subTest(objective=str(objective), failure=failure):
                    client, actor = self.client(TrainingLimits(2, None, None))
                    setattr(actor, failure, 2)
                    with self.assertRaises(pytrio.PyTrioError) as caught:
                        await run_update_async(client, objective, batch_fixtures()[1].data,
                                               pytrio.AdamParams(learning_rate=0.01))
                    self.assertEqual(len(actor.gradients), 0)
                    self.assertNotIn(EventType.TRAINER_OPTIMIZE_STEP, [e.type for e in actor.events])
                    if failure == "bad_count_index":
                        self.assertEqual(caught.exception.code, "validation.forward_output_count_mismatch")
                        self.assertEqual(caught.exception.details["chunk_index"], 1)
                    else:
                        self.assertEqual(caught.exception.code, "test.chunk_failed")
                        self.assertEqual(caught.exception.task_cuid, "local-run")

    async def test_sft_pipeline_keeps_logical_results_and_update_boundaries(self):
        client, actor = self.client(TrainingLimits(1, 20, 20))
        actor.gates[1] = asyncio.Event()
        published = []
        with patch("triotune.trainer.sft_trainer.trio.ServiceClient") as service:
            service.return_value.create_lora_training_client.return_value = client
            trainer = SFTTrainer("test-model", args=SFTConfig(
                batch_size=2, max_steps=3, max_in_flight=3,
                add_eos_token=False, output={"enabled": False},
            ))
        trainer._run_reporter.stream = io.StringIO()
        trainer.save_sampler_checkpoint_async = lambda **kwargs: asyncio.sleep(0)
        trainer.train_dataset = [{"text": text} for text in ("ab", "cdef", "ghijk", "lm", "nop")]
        record_metrics = patch.object(
            trainer._metrics_api,
            "record",
            side_effect=lambda row, *, step, **kwargs: published.append(
                (step, dict(row))
            ),
        )
        with record_metrics:
            task = asyncio.create_task(trainer.train())
            try:
                # Five physical FBs and three optimizers. The first response is held.
                await self.wait_for_events(actor, 8)
                self.assertEqual(trainer.state.global_step, 0)
                self.assertEqual(published, [])
                self.assertEqual([e.metadata.step for e in actor.events],
                                 [0, 0, 1, 1, 1, 2, 2, 3])
                actor.gates[1].set()
                await asyncio.wait_for(task, 10)
                self.assertEqual(trainer.state.global_step, 3)
                self.assertEqual(len(actor.gradients), 3)
                steps = [(step, row) for step, row in published if "train/loss" in row]
                self.assertEqual([step for step, _ in steps], [1, 2, 3], published)
                forward = [result["metrics"] for event, result in zip(actor.events, actor.results)
                           if event.type == EventType.TRAINER_FORWARD_BACKWARD]
                expected = [sum(r["loss_sum"] for r in forward[start:end]) /
                            sum(r["token_count"] for r in forward[start:end])
                            for start, end in ((0, 2), (2, 4), (4, 5))]
                np.testing.assert_allclose([row["train/loss"] for _, row in steps], expected)
                self.assertEqual(len(set(expected)), 3)
            finally:
                actor.gates[1].set()
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                await trainer.close()
