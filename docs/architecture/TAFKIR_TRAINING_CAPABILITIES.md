# Tafkir training capabilities

## Purpose

Tafkir provides coherent training workflows over shared training lifecycle and data foundations. It should make supervised training, fine-tuning, knowledge distillation, and reinforcement learning composable without turning them into one algorithm or duplicating Aljabr computation.

## Ownership

- **Aljabr**: tensors, numerical operations, autograd, neural-network/model execution primitives, optimizers, and compute backends.
- **Tafkir**: datasets and batching, training objectives and workflows, orchestration, sampling/collection, evaluation, checkpoints, experiment metadata, and artifact handoff.
- **AQLI**: optional inference/serving integration for remote teachers or deployment of trained policies. Core training must not depend on AQLI internals.

## Capability map

| Workflow | Owns in Tafkir | Shared foundations | Current boundary |
|---|---|---|---|
| Supervised training | target-driven objectives, fit/evaluate workflow, metrics and run lifecycle | data, trainer, Aljabr model/autograd/optimizer APIs | Existing canonical trainer is the reuse point; do not fork another loop |
| Fine-tuning | parameter-selection policy, adaptation configuration, task/data orchestration, evaluation | supervised trainer, model/checkpoint contracts, Aljabr adapters | Existing strategy API includes full-parameter and LoRA strategies; audit and consolidate before adding parallel abstractions |
| Knowledge distillation | teacher/student coordination, teacher execution policy, distillation objectives/weights, output cache and provenance | data, trainer lifecycle, checkpointing, Aljabr numerical objective implementation | Backend-neutral step/output contracts and logits objective exist; complete trainer lifecycle integration remains outstanding |
| Reinforcement learning | environment interaction, policy workflow, experience collection, rollout/replay, returns/advantages, algorithms and evaluation | trainer lifecycle, metrics/checkpoints, Aljabr tensor/autograd/optimizer APIs | Backend-neutral interaction contracts are the first implementation slice; algorithms and storage are future work |

## Shared training lifecycle

All workflows should reuse the same lifecycle concepts where they apply:

1. Validate immutable workflow configuration and capability requirements.
2. Resolve data/environment sources and model/policy adapters.
3. Initialize reproducible random state and record provenance.
4. Execute workflow-specific steps while reporting common progress and metrics.
5. Evaluate using explicit evaluation data/environments and policies.
6. Save resumable checkpoints and portable artifacts with workflow metadata.
7. Produce a typed summary and actionable diagnostics.

Do not force every workflow into a single batch shape. Supervised training consumes input/target batches; distillation consumes teacher/student outputs and optional labels; RL consumes environment transitions and either on-policy rollouts or off-policy replay. The shared layer is lifecycle and observability, not a universal Object-based batch.

## Reinforcement-learning contracts

The initial API lives in training/api/tafkir-trainer-api, package tech.kayys.tafkir.trainer.api.reinforcement:

- Environment<O,A>: reset/step/close boundary, independent of tensors and algorithms.
- EnvironmentStep<O>: resulting observation, finite scalar reward, terminal/truncation flags, and optional diagnostics.
- Policy<O,A>: maps an observation plus reproducibility context to an action decision.
- PolicyContext: immutable training/evaluation mode, episode/step indices, and per-decision seed.
- ActionDecision<A>: selected action and optional log-probability/value captured at decision time.
- Transition<O,A>: generic replay/rollout transition with separate terminal and truncation semantics.

A terminal transition does not bootstrap. A time-limit truncation ends the collected episode but may bootstrap from its final observation. This distinction must survive collection, storage, return calculation, and target construction.

## Incremental implementation sequence

1. **Foundation contracts** (this slice): generic environment, policy, action decision, step and transition contracts; validation tests; no tensor/backend dependency.
2. **Experience data**: episode/trajectory metadata, bounded on-policy rollout storage, and separate off-policy replay storage with deterministic sampling and checkpointable state.
3. **Return calculations**: discounted returns, masks, bootstrapping, generalized advantage estimation (GAE), and hand-calculated correctness tests.
4. **First complete algorithm**: PPO as an end-to-end on-policy reference, reusing Aljabr for forward/autograd/optimizer operations and Tafkir for orchestration.
5. **Discrete off-policy baseline**: DQN with replay, target-network update policy, and evaluation separation.
6. **Continuous control**: SAC/TD3 after action distributions, entropy/critic objectives, and replay contracts are stable.
7. **Agent/LLM workflows**: token/sequence-level sampling, grouped completions, reward models, reference-policy/KL controls, and PPO/GRPO/RLOO adapters. Keep these distinct from scalar-action environments while reusing lifecycle, metrics, provenance, and checkpoint infrastructure.
8. **Scale-out**: vectorized environments, asynchronous/distributed collection, prioritized replay, offline datasets, multi-agent and model-based methods only when supported by concrete use cases.

## Non-goals and guardrails

- No Python/Gymnasium dependency in the core API. Adapters may be optional.
- No tensor or autograd dependency in the backend-neutral interaction contracts.
- No duplicate optimizer, neural-network, or tensor implementation in Tafkir.
- No AQLI serving dependency in core training.
- No single replay abstraction that obscures the different correctness requirements of on-policy and off-policy algorithms.
- No algorithm capability claim until numerical, lifecycle, reproducibility, and runnable-example tests pass.
- JDK 28 features (including value objects and Vector API) should be adopted only after toolchain compatibility and measurable benefit are established; public contracts remain conventional Java records/interfaces for now.

## Current status

The RL foundation API is partial. It establishes typed contracts and tests for episode boundaries, finite rewards, optional policy statistics, and generic transitions. It does not yet implement storage, return/GAE calculations, algorithms, Aljabr training integration, environment adapters, or a complete RL trainer.
