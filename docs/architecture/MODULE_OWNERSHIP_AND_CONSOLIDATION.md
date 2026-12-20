# Tafkir Module Ownership and Consolidation

Status: Active consolidation baseline
Repository: andalus-ai/tafkir
Branch: refactor/tafkir-dependency-boundaries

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
| runtime/autograd/tafkir-ml-autograd | The public TafkirAutograd helper only delegates backward/zeroGrad to tensor methods; the same module also contains GGUF and Safetensors readers/writers, which are unrelated to autograd | The helper now accepts Aljabr Tensor directly and the module no longer depends on Tafkir ML-core. Follow up by extracting model-format IO into the serialization/model-format module after checking package consumers; retain only genuine autograd compatibility helpers here |
| training/optim/tafkir-learn-optim | The module contains learning-rate schedulers alongside fusion, gradient checkpointing, quantization, pruning and distillation helpers; it is not a cohesive optimizer-only artifact | Keep Tafkir-owned training schedules and adaptation workflows; move optimizer algorithms and reusable tensor kernels to Aljabr, and split unrelated capabilities into cohesive modules only where real consumers justify it |
| models/nn-core/tafkir-learn-nn | Legacy learn naming and Aljabr autograd dependency; README separately lists tafkir-nn | Compare public types and consumers; establish one canonical training/model API and deprecate duplicate facade |
| ml/core/tafkir-ml-core | Contains TafkirTensor/TafkirBackend wrappers over Aljabr plus separate estimator, metrics and model-selection utilities | Do not remove the whole module as a facade. Move or deprecate only the tensor/backend wrappers after consumers migrate to Aljabr; assess estimator/metrics/selection APIs independently for real Tafkir ownership |
| data/core/tafkir-data | The artifact is not a generic data core: `MNISTDataset` and `ImageAugmentation` both expose legacy `TafkirTensor` from `tafkir-ml-core`; its build also targets JDK 21 while the newer learn-data artifact targets JDK 25 | Treat it as a legacy tensor-backed dataset/augmentation surface. Migrate its two public classes and consumers to the canonical training-data tensor integration, then retire the artifact; do not merge it wholesale into the generic API |
| data/core/tafkir-learn-data | The module has generic dataset views/samplers alongside tensor-specific loader contracts. `Dataset.Sample` imports `GradTensor`, and `DataLoader` plus tests expose/use tensor batches and legacy `Dataset.Sample`; the GradTensor dependency is therefore not isolated to one unused type | Keep the artifact intact for now. First define a genuinely generic API boundary, move tensor loader/batch/sample APIs behind an explicit optional integration, migrate tests and consumers, then change dependency scopes. Do not simply change `api` to `implementation` or remove `Dataset.Sample` in this pass |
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


## Phase B progress — Aljabr dependency boundary

- [x] Refactored `TafkirAutograd` to accept Aljabr's `Tensor` contract directly for backward, seeded backward, and zero-gradient operations.
- [x] Removed the autograd artifact's direct dependency on `:ml:tafkir-ml-core`; it now depends on Aljabr tensor without requiring the Tafkir tensor wrapper.
- [ ] Extract GGUF/Safetensors IO currently colocated under the autograd artifact into a cohesive serialization/model-format boundary after package and downstream usage analysis.
- [ ] Extract tensor-specific dataset contracts from the generic data API and make Aljabr integration optional.

## Phase B audit — data boundary (2026-12-20)

The initial source inspection shows that a dependency-only edit would be unsafe:

- `tafkir-data` currently contains only the MNIST loader and image augmentation utility; both expose `TafkirTensor`, so this is a legacy tensor-backed utility artifact, not a generic dataset foundation.
- `tafkir-learn-data` has a generic-looking `Dataset<T>` API, but it still declares the deprecated `Dataset.Sample(GradTensor, GradTensor)` compatibility record. `DataLoader` also exposes tensor-backed batches/loaders, and existing tests construct `Dataset.Sample` directly.
- `TensorSample` is already in a tensor-named package, but that package placement alone does not make the enclosing artifact optional: the generic-facing `Dataset` and `DataLoader` surfaces still expose autograd types.
- The existing README describes inference/memory-contiguous tensor loading, which conflicts with Tafkir's training-only ownership and should be corrected as part of the public API migration.

Decision: do not remove `tafkir-data`, delete `Dataset.Sample`, or downgrade the `tafkir-learn-data` autograd dependency until source, tests, Gradle consumers, and downstream projects have migrated. The next implementation slice should extract a generic dataset/sampler/batching artifact and a separate Aljabr tensor integration, then move legacy MNIST/image utilities onto that integration. Keep this as one cohesive module split rather than adding per-feature projects.

The code change is source-level compatible for callers passing `TafkirTensor` because it implements Aljabr `Tensor`. It changes the compiled method descriptors, so published binary compatibility must be considered before release. No Gradle build or tests have been run in this remote editing session; CI validation is required before merge.

## Safe consolidation sequence

### Phase A — Establish one source of truth
- Add this ownership map.
- Correct public documentation and examples so they do not teach Tafkir-owned copies of Aljabr primitives.
- Inventory public classes, project dependencies, tests, examples, publication coordinates, and downstream consumers.

### Phase B — Remove dependency duplication
- Replace legacy project dependency paths with canonical project paths.
- Split the data API at the type boundary: generic datasets/samplers/batching must have no Aljabr or autograd types in public signatures; tensor batches, `Dataset.Sample` compatibility, and `TafkirTensor`-backed utilities belong in the optional tensor integration.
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
