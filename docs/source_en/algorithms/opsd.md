# OPSD

[中文](../../source_cn/algorithms/opsd.md) · [Documentation index](../index.md)

OPSD trains a student from a fixed step-zero teacher using sampled-token logprobs. The CLI entry point is `triotune rl train --algorithm opsd`. A runnable recipe is available in the [OPSD example](../../../examples/opsd/README.md).

## Training flow

The student and teacher use the same base model. The student is a trainable LoRA client. The teacher is a separate sampling client created from the unchanged base model or an explicitly configured teacher checkpoint. The teacher remains fixed throughout training.

For each row, the student receives a prompt rendered from the problem field and samples an on-policy completion. The teacher receives a privileged prompt rendered from the problem and reference solution, followed by that exact student completion. It scores the completion with `compute_logprobs` and does not generate another answer.

For each completion token, the detached advantage is

$$
A_t = \text{kl\_coef}\left(\log p_{teacher}(a_t \mid x_t^{teacher}) - \log p_{behavior}(a_t \mid x_t^{student})\right).
$$

Only completion targets participate in the policy loss. The prompt portion is masked. PyTRIO applies either `importance_sampling` or `cispo`, then the optimizer updates the student. After a successful update, the old student sampler is discarded. The next batch is sampled from a fresh snapshot.

## Data and prompts

Each training and validation row needs nonempty problem and solution text. The problem is rendered into the student prompt. The solution is available only to the teacher prompt.

The default templates are `{problem}` for the student and `{problem}\n{solution}` for the teacher. Template fields can use only `problem` and `solution`. Custom dataset columns can be mapped to these fields with `data.dataset_columns` or `--dataset-columns`.

## Objective and implementation limits

The implementation transfers logprobs for sampled tokens. It does not expose full vocabulary logits, so full-vocabulary KL/JSD and vocabulary-level pointwise clipping are unavailable. The optional CISPO loss clips sampled-token importance ratios. The importance ratio cap does not alter the `importance_sampling` loss.

The teacher strategy fields describe fixed, dynamic, and EMA choices, but the current Trainer runs only a fixed step-zero teacher. The token stabilization field is accepted by configuration but is not applied by the current objective. Student and teacher thinking flags are also retained in configuration and CLI parsing, while prompt rendering is controlled by the prompt templates.

## Reporting and checkpoints

Training and evaluation report sampled reverse-KL, loss, optimizer learning rate, gradient norm, and token counts. `reporting.report_to` supports SwanLab, TensorBoard, W&B, or disabled reporting.

Train checkpoints and sampler exports use the `opsd` algorithm identity. Sampler exports contain the student policy for inference. They do not contain the teacher or optimizer state.
