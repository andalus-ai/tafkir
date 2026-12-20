# Tafkir Module Ownership and Consolidation

Status: Active consolidation baseline
Repository: andalus-ai/tafkir
Branch: refactor/tafkir-module-consolidation

## Objective
Reduce Tafkir to a coherent training and adaptation framework. Remove duplicate computation foundations, overlapping public APIs, stale Gradle aliases, and modules that have no independent consumer value. Preserve compatibility deliberately rather than keeping duplicate implementations indefinitely.

A module is not considered unused solely because it is absent from the README; source references, Gradle consumers, tests, examples, published coordinates, and downstream repositories must be checked before removal.

## Canonical ecosystem boundary

| Concern | Owner | Tafkir relationship |
|---|---|---|
| Tensors, numerical algorithms, autograd, optimizer algorithms, neural computation primitives, backend/provider execution | Aljabr | Consume |
| Generic datasets, samplers, batching, training transforms and data pipelines | Tafkir | Own |
| Tensor-backed dataset/collation adapters | Optional Tafkir-Aljabr extension | Own adapter only |
| Trainer lifecycle, fit/evaluate loops, callbacks, experiment orchestration | Tafkir | Own |
| Supervised training, fine-tuning and adaptation workflows | Tafkir | Own |
| Distillation workflow, teacher/student orchestration and schedules | Tafkir | Own |
| RL environments, rollout/replay lifecycle, returns/advantages and algorithm orchestration | Tafkir | Own |
| Generic quantization algorithms/kernels and tensor-level contracts | Aljabr | Consume |
| QAT, calibration and training-time quantization adaptation workflows | Tafkir | Own |
| Inference-time quantization selection, model loading, serving and deployment | AQLI | Handoff |

## Initial repository findings

| Current surface | Evidence / risk | Target decision |
|---|---|---|
| runtime/autograd/tafkir-ml-autograd | Depends on Aljabr tensor but also exports a Tafkir ML-core dependency | Reduce to a narrow optional compatibility bridge; remove duplicated gradient semantics and unrelated ML-core dependency after consumer migration |
| training/optim/tafkir-learn-optim | Has legacy dependencies on Tafkir autograd, NN and data aliases; advertises an optimizer suite | Replace algorithm implementations with Aljabr optimizer APIs; retain only training-specific scheduling/policy if real consumers require it |
| models/nn-core/tafkir-learn-nn | Legacy learn naming and Aljabr autograd dependency; README separately lists tafkir-nn | Compare public types and consumers; establish one canonical training/model API and deprecate duplicate facade |
| ml/core/tafkir-ml-core | Publicly re-exports Aljabr core, tensor and CPU backend artifacts | Inspect source; remove pass-through facade if it adds no Tafkir-owned training behavior |
| data/core/tafkir-data and data/core/tafkir-learn-data | Both appear in project structure; former depends on Tafkir Aljabr integration, latter is documented canonical dataset API | Keep one generic data artifact; split optional tensor integration only after public API migration and consumer compile tests |
| inference/quantization/tafkir-quantizer-* | Quantizers are placed under an inference path, and AWQ depends on GPTQ | Reclassify by responsibility: Aljabr reusable algorithm/kernel, Tafkir training workflow, AQLI deployment policy. Remove artificial algorithm-to-algorithm coupling |
| Gradle compatibility aliases | Multiple project paths map to the same physical directory, including legacy ml, training and quantizer aliases | Migrate dependencies and scripts to canonical paths, then remove aliases |
| Root build configuration | JDK 25 toolchain, preview/Vector API/native-access flags applied broadly; publishing metadata contains historical repository coordinates | Centralize and scope build requirements; correct publication metadata after validating release compatibility |

These are audit findings and target decisions, not permission to delete public APIs without a migration.

## Proposed canonical module groups
Prefer existing cohesive directories. Do not create one Gradle project per algorithm.

- data/core: one generic training-data API. Tensor-specific sample, collation, and loader adapters are an optional integration.
- training/api: stable trainer and training-workflow contracts.
- training/loop: trainer lifecycle, fit/evaluate loops, callbacks, and orchestration.
- training/strategy: training-specific policies and strategies only.
- models/nn-*: only Tafkir-owned training/model composition not already a reusable Aljabr computation primitive.
- ml/*: retain only genuinely training-oriented capabilities with independent consumers; remove general-purpose computation facades.
- extensions/aljabr: narrow optional adapters, not a second implementation layer.
- inference/quantization: do not retain as a blanket home for all quantization. Split ownership by training workflow vs compute algorithm vs serving policy.
- ecosystem/*: optional developer tooling and integrations; none should be required by core training libraries.

## Safe consolidation sequence

### Phase A — Establish one source of truth
- Add this ownership map.
- Correct public documentation and examples so they do not teach Tafkir-owned copies of Aljabr primitives.
- Inventory public classes, project dependencies, tests, examples, publication coordinates, and downstream consumers.

### Phase B — Remove dependency duplication
- Replace legacy project dependency paths with canonical project paths.
- Remove duplicate Gradle aliases only after all internal references and CI scripts have migrated.
- Reduce the Aljabr bridge to optional adapters.
- Make generic data APIs independent of Aljabr; move tensor-only public contracts behind an optional integration.

### Phase C — Consolidate APIs and modules
- Choose one neural API and one training API.
- Remove duplicate optimizer/autograd/model-computation implementations after callers have migrated to Aljabr.
- Merge modules only when their public API and lifecycle are cohesive; otherwise remove redundant facades rather than creating a new umbrella module.

### Phase D — Reclassify quantization and model integrations
- Keep QAT, calibration and adaptation orchestration in Tafkir.
- Move reusable mathematical/kernel contracts to Aljabr through its own review.
- Keep inference-time selection and serving integration in AQLI.
- Keep training model-family adapters only when they provide training-specific behavior.

### Phase E — Verify and remove compatibility
- Add consumer compile tests proving generic Tafkir data works without Aljabr and tensor integration works when explicitly selected.
- Add tests proving Aljabr remains independent of Tafkir and ordinary AQLI inference does not require Tafkir.
- Run Gradle project listing, dependency reports, targeted tests, full build, boundary checks, and publication/POM checks.
- Remove deprecated aliases and APIs only after the compatibility window and downstream migration.

## Acceptance criteria
- Every Gradle project path maps to exactly one physical directory; no duplicate aliases remain without an explicit, time-bounded compatibility requirement.
- No Tafkir-owned tensor/autograd/optimizer/backend implementation competes with Aljabr.
- Generic dataset APIs compile without Aljabr dependencies.
- Training workflows can use Aljabr without introducing an AQLI dependency.
- Quantization responsibilities are unambiguous across Aljabr, Tafkir, and AQLI.
- No module remains solely as a package-name alias or pass-through facade.
- README, architecture docs, examples, CI and published metadata describe the same canonical APIs.
- JDK/preview/native flags and optional dependencies are scoped to modules that need them.
