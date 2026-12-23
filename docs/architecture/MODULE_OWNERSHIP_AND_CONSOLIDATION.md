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
| training/optim/tafkir-learn-optim | Tafkir `AdamW` and related optimizers operate directly on the legacy `Parameter`/`GradTensor` raw-float-array API; Aljabr already ships `plugins/ml/aljabr-optim` with tensor-based SGD, AdamW, Adagrad, Adadelta, Lion, Nadam, RAdam and RMSProp. The Tafkir module also mixes schedulers, fusion, checkpointing, quantization, pruning and distillation helpers | Migrate optimizer consumers to Aljabr optimizer APIs and remove duplicate optimizer algorithms after parity/consumer checks. Keep Tafkir-owned schedules and training workflows; classify the unrelated helpers separately instead of retaining them in an optimizer artifact |
| models/nn-core/tafkir-learn-nn | Source audit confirms a second public `NNModule`, `Parameter`, and `Linear` stack using unresolved `GradTensor`; Aljabr already provides `core.nn.NNModule`, `Parameter`, `Linear`, backend-aware state/parameter registration, and explicit tensor ownership | Treat Tafkir NN layers and parameter wrappers as legacy compatibility surface. Inventory every Tafkir model consumer, migrate computation to Aljabr model APIs, then deprecate/remove duplicate layers; retain only genuinely training-specific model composition/orchestration |
| ml/core/tafkir-ml-core | Contains TafkirTensor/TafkirBackend wrappers over Aljabr plus separate estimator, metrics and model-selection utilities | Do not remove the whole module as a facade. Move or deprecate only the tensor/backend wrappers after consumers migrate to Aljabr; assess estimator/metrics/selection APIs independently for real Tafkir ownership |
| data/core/tafkir-data | The artifact contains MNIST loading and image augmentation APIs that expose legacy `TafkirTensor`; it is not a generic data foundation | Treat it as a legacy tensor-backed utility surface. Migrate consumers to the canonical training-data tensor integration before retiring it |
| data/core/tafkir-learn-data | The canonical `tech.kayys.tafkir.train.data` package mixes generic dataset operations with tensor-specific `DataLoader` factories/collators; `Dataset.Sample` imports `GradTensor`. The separate `tech.kayys.tafkir.ml.data` namespace is already documented as deprecated compatibility API, with several forwarding adapters into the canonical namespace | Keep `train.data` canonical and `ml.data` compatibility-only. Split generic contracts from tensor-backed loader/sample implementations at the public type boundary; preserve legacy signatures through adapters until consumers migrate. Do not add a third competing data namespace or a new module until the source split is complete |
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
- [ ] Remove duplicate Aljabr SafeTensors loader sources from the Tafkir autograd artifact after consumer and dependency migration; move Tafkir-owned GGUF/legacy SafeTensors adapters behind a format boundary.
- [ ] Extract tensor-specific dataset contracts from the generic data API and make Aljabr integration optional.

### Phase B3 — Data API source audit

The deeper package audit adds two important details to the original finding:

- `tech.kayys.tafkir.train.data` is the canonical namespace. It contains generic dataset operations, samplers, generic loader runtime helpers, and tensor-specific APIs in the same artifact. In particular, `Dataset.Sample` directly references `GradTensor`, while `DataLoader` exposes tensor collators, tensor batches, and tensor dataset factories.
- `tech.kayys.tafkir.ml.data` is not a second namespace to develop further. Its package documentation already marks it deprecated, and its `Dataset` implementation delegates selected operations through `DatasetAdapters` to the canonical `train.data` package. Preserve it only as a compatibility surface while callers migrate.
- `tafkir-data` is a distinct legacy module containing MNIST and image augmentation utilities that expose `TafkirTensor`; it is not a generic data API and should not be merged wholesale into the training-data core.
- The old `tafkir-learn-data` README described inference data loading and MultiTensor bridging. That contradicted Tafkir's training-only responsibility and has been corrected to describe the current ownership and migration constraints.

Implementation decision: keep `tech.kayys.tafkir.train.data` as the sole canonical namespace, do not add a third API namespace, and do not move classes by package-name similarity alone. First split generic `Dataset<T>`/sampler/batching contracts from tensor-specific `DataLoader`, collator, and sample APIs. The legacy `ml.data` surface remains deprecated and must not receive new features. Because current `DataLoader` signatures are mixed, changing only the Gradle dependency scope would be incorrect.
- [ ] Migrate `tafkir-learn-nn` model computation and `tafkir-learn-optim` algorithms to Aljabr `core.nn` and `aljabr-optim`; keep compatibility facades only for a bounded migration window.

### Phase B2 — Model and optimizer source-of-truth audit

The repository comparison now confirms concrete overlap rather than only naming similarity:

- Tafkir `tech.kayys.tafkir.ml.nn.NNModule` and `Parameter` expose `GradTensor` in forward, parameter, and state-dictionary APIs. The checked-in Tafkir autograd source tree does not declare `GradTensor`.
- Aljabr `tech.kayys.aljabr.core.nn.NNModule` already provides module composition, parameter registration, train/eval mode, parameter traversal, device movement, and lifecycle-aware state ownership using `Tensor`.
- Both repositories provide a `Linear` layer. Aljabr's implementation uses its `Tensor` and explicit `ComputeBackend`; Tafkir's implementation is bound to `GradTensor`.
- Tafkir `AdamW` updates `float[]` values obtained from its legacy parameter API. Aljabr's `plugins/ml/aljabr-optim` already contains tensor-based optimizer implementations, including AdamW and SGD.

This audit does not authorize immediate deletion: downstream models and training modules may still compile against Tafkir FQCNs. The next safe step is a complete internal consumer map and compile fixtures for the Aljabr replacements. Do not create a new Tafkir tensor wrapper or duplicate Aljabr optimizer algorithms to bridge the gap.

The code change is source-level compatible for callers passing `TafkirTensor` because it implements Aljabr `Tensor`. It changes the compiled method descriptors, so published binary compatibility must be considered before release. No Gradle build or tests have been run in this remote editing session; CI validation is required before merge.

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


### Phase B4 — Serialization and model-format ownership audit

The source audit found three distinct concerns that must not be collapsed into one serializer artifact:

1. **Aljabr SafeTensors FFM loader duplication.** Tafkir's `runtime/autograd/tafkir-ml-autograd/src/main/java/tech/kayys/tafkir/safetensor/loader` sources declare the package `tech.kayys.aljabr.safetensor.loader`. Aljabr already owns the canonical loader in `engine/safetensor/aljabr-safetensor-loader`, including the FFM parser, tensor views, load result, and tests. Keeping the same Aljabr package implementation inside Tafkir risks duplicate fully qualified classes and split source-of-truth. These files belong to Aljabr; Tafkir should consume the published Aljabr artifact rather than package another implementation.
2. **Legacy Tafkir format adapters.** `tech.kayys.tafkir.ml.gguf` and `tech.kayys.tafkir.ml.safetensors` read/write `TafkirTensor` directly. They are format-specific compatibility adapters, not autograd. The legacy SafeTensors reader contains a deliberately incomplete JSON parser path and must not be presented as the canonical production loader. GGUF reader/writer also require format fixtures and correctness validation before being retained as supported implementations.
3. **The current serializer artifact is not a model-format foundation.** `runtime/serialization/tafkir-serializer` contains NumPy, pickle, and Python bridge utilities. Its sources declare `tech.kayys.tafkir.ml.serialize` while living under a different directory package path, and it depends on estimator/persistence/core APIs. The pickle implementation is a limited custom subset, not a general Python pickle implementation; the generated Python bridge includes placeholder prediction behavior. Do not use this artifact as the destination for GGUF/SafeTensors without first redesigning its scope.

**Ownership decision**

- Aljabr owns tensor storage, tensor views, FFM/memory mapping, SafeTensors parsing/loading, and reusable model-format primitives that operate on Aljabr tensor contracts.
- Tafkir owns training-specific checkpoint orchestration, training state, optimizer/scheduler state coordination, and training metadata. It may provide optional adapters to Aljabr format APIs.
- AQLI owns inference model loading orchestration, runtime-specific model resolution, and serving-time lifecycle. It consumes Aljabr format/loading capabilities and must not depend on Tafkir for ordinary inference.
- No Python runtime, pickle execution, or Python bridge is required by Tafkir's core serialization boundary. Any Python interoperability should be an isolated optional integration with explicit compatibility tests and security documentation.

**Safe migration sequence**

1. Map every Tafkir source, test, example, Gradle dependency, and downstream consumer of the duplicated `tech.kayys.aljabr.safetensor.loader` FQCNs. Confirm the Aljabr loader artifact/version is available through the composite build and publication path.
2. Remove the duplicated Aljabr-package sources from Tafkir only after consumer compilation is redirected to Aljabr's canonical artifact. Keep the autograd artifact focused on autograd compatibility helpers.
3. Introduce format-level fixtures before changing legacy GGUF/SafeTensors behavior: valid files, truncated headers/data, unsupported dtypes, malformed metadata, offset overflow/overlap, empty tensors, and round-trip interoperability with independently generated files.
4. Replace `TafkirTensor`-bound legacy adapters with thin, explicitly deprecated compatibility facades over Aljabr format APIs where semantics match. Do not preserve known-incomplete readers as production fallbacks.
5. Re-scope or retire `tafkir-serializer` only after its three current utilities have independent consumer and compatibility decisions. Do not silently turn it into a catch-all format module.

**Required correctness gates**

- No duplicate `tech.kayys.aljabr.*` implementation packages are compiled into Tafkir artifacts.
- SafeTensors parsing validates header size, dtype, shape product, byte length, offsets, non-overlap, and file bounds using overflow-safe arithmetic.
- GGUF parsing validates version, counts, metadata types, alignment, tensor dimensions, offsets, and quantized block sizes against the format specification.
- Reader APIs define ownership/lifetime for mapped memory and tensor views; close behavior and concurrent reads are tested.
- Round-trip tests are supplemented by cross-implementation fixtures; a writer must not validate itself solely through its own reader.
- Pickle support is not advertised as general Python interoperability unless it passes a real Python-generated and Python-consumed compatibility suite, with untrusted-input execution risks explicitly addressed.
