# Tafkir

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![JDK target](https://img.shields.io/badge/JDK-28%20strategic%20target-orange.svg)](https://openjdk.org/)

**Tafkir is the Java training and adaptation framework in the Andalus AI ecosystem.** It builds on [Aljabr](https://github.com/andalus-ai/aljabr) for computation and hands trained artifacts to [AQLI](https://github.com/andalus-ai/aqli) for inference and serving.

Tafkir focuses on the workflows around learning—not on maintaining a second tensor engine, autograd system, optimizer implementation, hardware backend, or inference runtime.

## Ecosystem responsibilities

| Project | Owns |
|---|---|
| **Aljabr** | Tensors, numerical and linear-algebra foundations, autograd, optimizer algorithms, neural computation primitives, model computation contracts, execution providers, reusable quantization algorithms/kernels |
| **Tafkir** | Datasets and training data pipelines, training lifecycle, fit/evaluate orchestration, supervised training, fine-tuning, knowledge distillation, reinforcement-learning workflows, experiment and checkpoint policy, QAT workflows |
| **AQLI** | Inference sessions, model loading for serving, request scheduling, generation, streaming, deployment, serving APIs and inference-time runtime policy |

Dependency direction is one-way: Tafkir consumes Aljabr. Aljabr does not depend on Tafkir. AQLI inference must not require Tafkir.

## What Tafkir provides
- **Training lifecycle:** trainer APIs, fit/evaluate loops, callbacks, validation and experiment orchestration.
- **Training data:** datasets, samplers, batching, collation, transforms and training-oriented preprocessing.
- **Supervised learning and fine-tuning:** reusable training workflows over Aljabr computation.
- **Knowledge distillation:** teacher/student orchestration, distillation schedules, objectives and evaluation.
- **Reinforcement learning:** environment integration, rollout/replay lifecycle, returns/advantages and algorithm workflows.
- **Adaptation workflows:** QAT, calibration and training-time quantization policies.
- **Developer tooling:** optional CLI, examples, notebook and external-framework integrations.

A capability is considered supported only when its implementation, tests and documented maturity agree. An API type or module directory alone is not evidence of a complete algorithm.

## Dependency and modularity principles
- Keep generic dataset and training APIs usable without loading optional Aljabr tensor integrations.
- Use Aljabr-owned tensor, autograd, optimizer and neural computation contracts; do not fork them.
- Keep integrations optional and narrowly scoped.
- Prefer a small number of cohesive modules over one module per algorithm or Python package.
- Keep AQLI serving concerns out of Tafkir.
- Keep compatibility adapters temporary, documented and covered by migration tests.

## Project structure
The Gradle project layout is under active consolidation. The canonical ownership map and migration sequence are maintained in [Module Ownership and Consolidation](docs/architecture/MODULE_OWNERSHIP_AND_CONSOLIDATION.md). Do not infer that every historical Gradle alias or directory is a supported public module.

## Build and compatibility
JDK 28 is the strategic target. The root build toolchain and individual modules may have transitional compatibility constraints; the badge is not a claim that every module, dependency or build plugin already supports JDK 28.

Use the repository's Gradle wrapper and consult module-specific build instructions. Optional accelerator, native, notebook and external-framework dependencies must not be required for the core training libraries.

## Architecture and contribution guidance
- [Architecture](ARCHITECTURE.md)
- [Module Ownership and Consolidation](docs/architecture/MODULE_OWNERSHIP_AND_CONSOLIDATION.md)
- [Repository Instructions](AGENTS.md)

New code must follow the ownership and dependency rules in AGENTS.md.
