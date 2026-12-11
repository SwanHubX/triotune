# Triotune architecture

[中文](../../source_cn/concepts/architecture.md) · [Documentation index](../index.md)

Triotune organizes client-side training behavior around PyTRIO's public API. Triotune owns dataset normalization, reward and advantage construction, token-level trajectory alignment, trainer loops, evaluation requests, and local run records. PyTRIO owns model execution, tokenization, sampling, optimization, and cloud checkpoint storage.

Triotune's training interface covers text workflows. Your PyTRIO service determines model availability, account permissions, and how remote execution is provisioned. [Installation and compatibility](../get-started/installation.md)

## Follow a training update

1. Triotune loads and validates the data. SFT consumes supervised rows, DPO consumes preference pairs, and PPO-family and prompt OPD sample responses from prompts. AgentRL also executes tools and scores episodes. [Data formats](../guides/datasets.md#supported-dataset-formats)
2. The trainer constructs loss inputs for PyTRIO. Examples include supervision masks in SFT, rewards and advantages in PPO-family training, and token scores from a fixed teacher in OPD. [Algorithm guides](../algorithms/index.md)
3. PyTRIO executes the update. Triotune schedules validation and records metrics and checkpoints according to the run configuration. [Run artifacts and metrics](../guides/logging-and-metrics.md)

## Where work can overlap

Standard PPO-family rollouts collect a batch, update the policy, and then collect the next batch. With asynchronous prefetch enabled, the trainer can collect the next batch from a fixed policy snapshot while updating the current batch. The snapshot has a policy version, so queued rollouts can be checked against the configured policy-age limit. Consecutive trainer updates still follow the training loop's order. [PPO-family rollout scheduling](../algorithms/ppo-family.md#optional-asynchronous-rollouts)

AgentRL also controls how many episodes can run at once. Episode concurrency controls work within collection, while the rollout schedule controls overlap with training. [AgentRL rollout scheduling](../services/agentrl/rewards-and-trajectories.md#asynchronous-rollout-scheduling)

To integrate a custom trainer or workflow, see the [Python API](../interfaces/python-api.md) and [package overview](../../../triotune/README.md).
