# Tafkir Data API Extraction Audit

**Snapshot:** 2026-12-09  
**Repository baseline:** `main` at `276738475c76c4feababcc83d3345f3872b4667c`  
**Scope:** `:data:core:tafkir-learn-data`, its Gradle wiring, and the generic/tensor API boundary.  
**Status:** Source inventory plus Stage 1 generic batching extraction implemented on this branch; Gradle validation is pending. This is not a completed repository-wide or downstream-consumer inventory.

## Executive decision

Do not move or delete data classes in this slice. The current API mixes generic dataset operations and tensor/autograd-specific public types inside the same public classes and artifact. A mechanical file move would either break existing callers or leave the supposedly generic artifact coupled to Aljabr.

Keep `tech.kayys.tafkir.train.data` as the canonical namespace for now and `tech.kayys.tafkir.ml.data` as the deprecated compatibility namespace. Before an artifact split, decide the public compatibility/versioning strategy for the tensor-specific members currently exposed from canonical classes. Do not introduce a third parallel Dataset/DataLoader namespace.

## Repository and Gradle inventory

| Item | Current evidence | Implication |
|---|---|---|
| Canonical data implementation | `:data:core:tafkir-learn-data` maps to `data/core/tafkir-learn-data` | This is the actual module to audit and migrate first |
| Existing `:data:core:tafkir-data` | `data/core/tafkir-data` contains `tech.kayys.tafkir.data` image augmentation and MNIST dataset code | It is a separate older data module; do not silently repurpose it as the training data API |
| `:data:core:tafkir-train-data` | `settings.gradle.kts` declares a conditional alias to `data/core/tafkir-train-data`, but that directory is absent from the inspected main tree | This is not currently a real Gradle project or a ready-made extraction target |
| Aljabr dependency | `tafkir-learn-data/build.gradle.kts` declares `api(project(":ml:tafkir-ml-autograd"))` | Autograd is part of the published compile-time surface today |
| Other data dependencies | Aljabr model/tokenizer SPIs are currently `implementation` dependencies | Reassess separately; do not change them as part of the tensor split without API evidence |

## Public API coupling inventory

### Generic-looking contracts with direct tensor leakage

- `train/data/Dataset.java` imports `GradTensor` for the nested public `Dataset.Sample(GradTensor input, GradTensor label)` record. The other dataset operations are generic, but this nested type prevents the class from being compiled without autograd.
- `train/data/DataLoader.java` is 2,146 lines and imports both `GradTensor` and `VectorOps`. It combines generic iteration/builders with tensor-specific builders, collation, tensor dataset factories/splits, sequence-length helpers, and nested tensor batch result records.
- `train/data/GenericDataLoaderBuilderSupport.java` has no direct `GradTensor` reference. Stage 1 routes sampler construction through `SamplerFactories` and generic length extraction through `GenericSequenceLengths`, rather than tensor-bearing `DataLoader` static methods.
- `train/data/GenericDataLoaderRuntime.java` has no direct `GradTensor` import. Stage 1 removes its `TensorBatching` dependency; generic index planning and fixed-size batching now go through `GenericBatching`.
- `train/data/TensorBatching.java` remains as a tensor-runtime facade and delegates shared index/batch planning to `GenericBatching`; tensor collation remains separate.

### Tensor-specialized implementation files

| File | Observed responsibility | Target ownership |
|---|---|---|
| `TensorDataLoaderBuilderSupport.java` | Tensor dataset builder and `GradTensor[]` length extraction | Optional Aljabr/tensor integration |
| `TensorDatasetSupport.java` | Tensor sample storage and tensor split delegation | Optional Aljabr/tensor integration |
| `TensorDatasetSamples.java` | Tensor tuple validation/materialization and batched tensor splitting | Optional Aljabr/tensor integration |
| `TensorCollators.java` | Stack/pad/mask tensor samples and create tensor batches | Optional Aljabr/tensor integration |
| `TensorBatchCollator.java` | Tensor dataset collation facade | Optional Aljabr/tensor integration |
| `TensorBatching.java` | Former tensor-runtime pass-through to `GenericBatching` | Removed in Stage 4; both runtimes call `GenericBatching` directly |
| `TensorDatasetSplits.java`, `ClassStratifiedTensorDatasetSplits.java`, `MultiLabelStratifiedTensorDatasetSplits.java` | Tensor-specific split/fold operations | Optional Aljabr/tensor integration |
| `TensorDataLoaderRuntime.java`, `TensorDataLoaderConfig.java`, `TensorDataLoaderBuilderState.java` | Tensor loader runtime/configuration | Optional Aljabr/tensor integration |

The tensor surface is larger than the nested `Dataset.Sample` record. In particular, `DataLoader.Batch`, `DataLoader.PaddedBatch`, `DataLoader.TensorDatasetAdapter`, `DataLoader.TensorBuilder`, and the many tensor factory/split methods are public members of the current `DataLoader` class.

## Compatibility and packaging constraint

The current canonical FQCNs are already used for both generic and tensor-specialized members. Splitting the current `DataLoader` into two artifacts while preserving the same fully qualified class is not a simple source-file move: the generic and tensor classes cannot both define `tech.kayys.tafkir.train.data.DataLoader` on the same classpath.

A compatible staged design therefore needs an explicit decision among:
1. Keep the current public class/artifact as a compatibility facade for a transition period, accepting that its published API still exposes autograd until a planned breaking release.
2. Introduce a clearly named tensor integration API (for example, a dedicated tensor loader/batch facade) and deprecate tensor-specific static/nested members on `DataLoader`; remove those members only under the repository's chosen compatibility policy.
3. Publish a generic-only artifact after generic public types and their dependencies are genuinely tensor-free, with the tensor integration artifact depending on that generic artifact.

Do not claim the generic artifact is tensor-independent while `Dataset.Sample`, `DataLoader.Batch`, or other public generic-class members still expose `GradTensor`. Do not add a parallel API namespace simply to avoid making the compatibility decision.

## Legacy namespace status

The `ml/data` package remains present beside `train/data` in the same Gradle artifact, including its own `Dataset.java` and `DataLoader.java` implementations. PR #22 added lazy `DatasetAdapters` and deprecation/migration guidance, but that bridge alone does not prove the legacy implementation delegates all shared algorithms to the canonical implementation.

Before consolidating or deleting legacy files, inventory every in-repository reference in source, tests, examples, Gradle module dependencies, reflection/service descriptors, and public documentation. Also identify known downstream consumers where possible. Preserve compatibility with delegating adapters where feasible; do not assume the dataset adapter covers legacy DataLoader or tensor APIs.

## Required next implementation sequence

1. **Complete consumer inventory.** Search both package namespaces across production source, tests, examples, scripts, generated code, service descriptors, and module dependencies. Record each consumer and whether it uses generic or tensor-specific APIs. Include downstream repositories only where their source is available.
2. **Extract generic mechanics in place first.** Remove generic runtime's dependency on `TensorBatching`; isolate batch-count, epoch-index, and batch-plan algorithms in tensor-free helpers. Make the generic builder depend on generic sampler/length contracts rather than tensor-bearing `DataLoader` static methods.
3. **Define typed tensor boundary.** Design tensor sample, tensor dataset, collator, batch, padded-batch, and loader contracts as an opt-in Aljabr integration. Keep model/autograd imports out of generic contracts.
4. **Add compile-time consumer fixtures.** One fixture must compile against the generic artifact without Aljabr/autograd on its classpath; another must compile with the tensor integration. These are stronger evidence than package-level unit tests.
5. **Migrate consumers and compatibility facades.** Migrate canonical trainer, preprocessing, NLP/model, multimodal, and examples. Keep deprecated entry points delegating to canonical implementations where possible.
6. **Remove dependency only after proof.** Change the generic artifact's dependency graph only after both fixtures and all affected module tests pass. Retain or remove old nested APIs according to an explicit release/compatibility decision.

## Incremental migration status (2026-12-10)

- Added `train.data.tensor.TensorSample` and `TensorDataLoaders` as additive tensor-package entry points. Existing nested `Dataset.Sample` and tensor loader APIs remain available.
- Added `train.data.tensor.TensorBatch` and `PaddedTensorBatch` with adapters to the nested `DataLoader.Batch` and `DataLoader.PaddedBatch` records. Validation is deliberately delegated to the established nested contracts to avoid behavioral drift.
- Added `train.data.tensor.TensorDatasets` as a focused entry point for tensor-backed dataset construction, classification/binary label encoding, and basic class/binary weighting helpers. It delegates to the established `DataLoader` factories and does not duplicate tensor materialization or weighting algorithms.
- Added `train.data.tensor.TensorDatasetSplits` for random splits, k-fold/repeated k-fold, group k-fold, and time-series split entry points. The facade delegates to the established split factories; specialized stratified and multi-label variants remain on the compatibility surface pending a complete consumer/API inventory.
- These types still compile in `:data:core:tafkir-learn-data` and still depend on Aljabr autograd. They do not yet provide a tensor-independent generic artifact or prove that the Aljabr dependency can be downgraded.
- Tests have been added for conversion, collation, padding, and defensive length-array copies; CI must complete the Tafkir compile/test stages before these changes are considered verified.

## Stage 1 implementation status (2026-12-10)

Implemented on this branch:
- Added `GenericBatching` for sampler-aware epoch indices, fixed-size batches, and batch counts, reusing the existing validated `DataLoaderBatchingRules`.
- Changed `GenericDataLoaderRuntime` to depend on `GenericBatching`, not `TensorBatching`.
- Changed `GenericDataLoaderBuilderSupport` to use `SamplerFactories` directly and `GenericSequenceLengths` for generic length extraction, removing calls to tensor-bearing `DataLoader` static helpers.
- Kept `TensorBatching` as an internal tensor-runtime facade that delegates shared planning to `GenericBatching`.
- Added focused tests for generic batching and generic sequence-length extraction.
- Preserved the newly introduced `train.data.tensor` public migration seam (`TensorSample`, `TensorBatch`, `PaddedTensorBatch`, and `TensorDataLoaders`) from the current main branch; this work does not replace or duplicate those APIs.

Validation limitation: Gradle tests and dependent-module compilation have not been run in this editing session. CI validation is required. The autograd API dependency remains unchanged because public `Dataset.Sample` and `DataLoader` tensor APIs still expose `GradTensor`.

## Validation requirements

- Run the complete `:data:core:tafkir-learn-data:test` suite after each behavioral extraction.
- Compile dependent trainer, preprocessing, NLP/model, multimodal, and integration modules.
- Add parity tests for legacy-to-canonical delegation and preserve lazy behavior.
- Test generic compile fixtures with no Aljabr artifacts present; test tensor integration separately.
- Verify deterministic sampling/epoch behavior, partial batches, empty/small datasets, invalid shapes/configuration, and streaming resource cleanup.
- Run the repository boundary checks and inspect generated POM/module metadata for the new dependency graph.
- Report unrun builds or unavailable downstream consumer scans explicitly; source inventory is not runtime validation.

## Explicit non-goals for this slice

- No new dataframe implementation.
- No new dataset namespace.
- No wholesale package rename or mass deletion.
- No change to Aljabr tensor/autograd semantics.
- No claim of JDK 28 build support based only on the toolchain target.
- No removal of the current autograd dependency before the public API and consumer migration are proven.


## Stage 2 implementation status (2026-12-10)

Implemented on the Stage 2 branch:

- TensorBatch now validates its tensor references and compatible batch dimensions directly through the shared DataLoaderTensorBatchValidationRules; constructing the new contract no longer instantiates the legacy DataLoader.Batch.
- PaddedTensorBatch now validates tensor references, length copies, padded dimensions, masks, and aligned batch dimensions directly through the same shared rules; constructing it no longer instantiates the legacy DataLoader.PaddedBatch.
- The explicit from(...) and toLegacyBatch() methods remain as compatibility adapters. They are the only remaining direct DataLoader references in these two records.
- Added tests for standalone validation, incompatible batch dimensions, padded length validation, and defensive copies.

This is a contract-consolidation step, not yet the optional-artifact extraction. Both records still use GradTensor and the validation rules remain in the current artifact. TensorDataLoaders, tensor datasets, collators, and the large legacy DataLoader tensor surface still need extraction and consumer migration. The generic artifact must continue exporting autograd until compile-time consumer fixtures prove that the public API no longer exposes it.


## Tensor sequence sampling facade

Added `train.data.tensor.TensorSequenceSampling` as a focused entry point for tensor-oriented sequence length extraction, length-bucket sampling, and token-budget batching. The facade delegates to `DataLoader`'s existing public methods, so algorithm behavior and validation remain single-sourced and legacy callers are unaffected. Tests cover index conservation, token/example budget constraints, dataset-based length extraction, and invalid inputs.

This does not complete extraction: the facade still resides in `tafkir-learn-data`, and its tensor sample/length APIs still require the Aljabr autograd API. `DataLoader` retains its original public methods for compatibility. A future artifact split still requires a separate consumer inventory and moving tensor-facing contracts, result types, and implementation behind an optional integration module.

## Tensor data diagnostics facade

Added `train.data.tensor.TensorDataDiagnostics` for classification and multi-label distribution diagnostics, distribution drift comparisons, and padding-efficiency reporting. The facade delegates to existing `DataLoader` methods and preserves the established report types. Focused tests cover empty input and null handling. Existing methods remain available for compatibility.

The tensor diagnostics still consume `DataLoader.Batch`/`PaddedBatch` and Aljabr-backed tensor data. They therefore remain in `tafkir-learn-data`; no claim is made that generic data APIs are now free of Aljabr dependencies.


## Sampler contract audit (2026-12-20)

The sampler implementation has a useful tensor-free seam, but the current artifact/package still mixes generic contracts with dataset-aware convenience factories.

### Tensor-independent sampler contracts and algorithms

The following public contracts and implementations operate on dataset indices, primitive arrays, and Java collections; they do not require `GradTensor`:

- `IndexSampler` and `BatchSampler`.
- `SequentialSampler`, `RandomSampler`, `SubsetSampler`, and `DistributedSampler`.
- `WeightedRandomSampler`, `LengthBucketBatchSampler`, and `TokenBudgetBatchSampler`.
- `ClassBalancedBatchSampler`, `StratifiedBatchSampler`, and `MultiLabelBalancedBatchSampler`.

The algorithms are not inherently tensor-specific. They should be reusable by generic data loading, supervised training, fine-tuning, and future RL/offline dataset pipelines without introducing Aljabr types.

### Remaining coupling at the convenience boundary

- `SamplerFactories` includes overloads that accept `Dataset<?>` and extract sequence lengths. Those overloads inherit the current `Dataset` contract's Aljabr exposure through the deprecated nested `Dataset.Sample` record.
- The primitive-array overloads in `SamplerFactories` are tensor-independent.
- `SequenceLengthSupport` should remain generic over item type and `ToIntFunction`; its dependency on the current `Dataset` type is the only reason it cannot yet move with a truly independent generic dataset contract.
- `DataLoaderCounts` delegates to package-internal count validation rules and has no tensor semantics. It is a small shared utility, not a reason to couple sampler algorithms to Aljabr.
- `TokenBudgetBatchSampler.report(...) ` returns `TokenBudgetBatchReport`, which is a generic report over sequence lengths and batch indices, not a tensor result.

### Extraction decision

Do not duplicate or rewrite these algorithms. In the next extraction slice:

1. Extract or expose the primitive-array/index-based sampler contracts and implementations as a cohesive generic sampling unit.
2. Keep dataset-based convenience overloads as thin adapters at the current data API boundary until a tensor-free generic dataset contract exists.
3. Preserve current public FQCNs and compatibility through delegating facades if an artifact/package move is required.
4. Add parity tests for deterministic seeds, epoch behavior, replacement vs. no-replacement, shard size conservation, batch-size alignment, and token-budget constraints before changing implementation ownership.
5. Keep `:data:core:tafkir-learn-data` exporting autograd while `Dataset.Sample` and `DataLoader` public tensor members remain in its API.

**Conclusion:** sampler algorithms are a good early extraction candidate, but the safe first change is a generic sampler contract/implementation unit with compatibility facades—not a broad move of `Dataset`, `DataLoader`, or the entire data module. This audit does not claim an artifact split or test verification.


## Generic sampler contract tests (2026-12-20)

Added `GenericSamplerContractsTest` to pin the behavioral contracts before changing implementation ownership. It covers:

- Seed determinism and no-replacement uniqueness for `RandomSampler`, plus bounded indices and repeatability with replacement.
- Distributed shard sizes, padded coverage, drop-last conservation, and deterministic epoch-specific reshuffling.
- Length-bucket index conservation, dataset-size validation, and drop-last alignment.
- Token-budget and maximum-example constraints, including the documented single-example over-budget case, plus index conservation and dataset-size validation.

These are focused contract tests, not a complete statistical-quality test suite. They do not establish uniformity or class-balance quality over repeated trials. The implementation remains in its current artifact and the Aljabr dependency remains unchanged.


## Stage 3 implementation status (2026-12-20)

Implemented on the Stage 3 branch:

- Added a tensor-package `TensorCollation` implementation for dedicated `TensorSample` batches and variable-length padded batches.
- Changed `TensorDataLoaders.tensorBatchCollate()` to construct `TensorBatch` directly instead of converting through the legacy `DataLoader.Batch` collator.
- Added `TensorDataLoaders.tensorPaddedBatchCollate(...)` to produce `PaddedTensorBatch` directly from `TensorSample` values.
- Kept `TensorDataLoaders.batchCollate()` and the existing `DataLoader` collators as compatibility entry points; the legacy sample/padded/pair collators now delegate to the tensor-package implementation instead of retaining a second stack/pad implementation.
- Added focused tests for direct tensor collation, padded values/masks/lengths, empty batches, and incompatible trailing dimensions.

This extracts the new tensor-package collation path but does not yet move tensor loader runtime, builders, datasets, or the old public `DataLoader` surface into a separate Gradle artifact. `GradTensor` remains required by the current artifact. Do not downgrade/remove the autograd `api` dependency until generic-only and tensor-enabled compile fixtures exist and pass.
## Standalone sampler artifact extraction (2026-12-20)

Moved the tensor-independent sampling contracts and implementations into `:data:core:tafkir-learn-sampling` while preserving the existing `tech.kayys.tafkir.train.data` package/FQCNs. The extracted set is `IndexSampler`, `BatchSampler`, `SequentialSampler`, `RandomSampler`, `SubsetSampler`, `DistributedSampler`, `WeightedRandomSampler`, `LengthBucketBatchSampler`, `TokenBudgetBatchSampler`, and `TokenBudgetBatchReport`. The new module uses only the JDK and owns its dataset-size validation helper; it does not depend on `Dataset`, `DataLoader`, Aljabr, or autograd.

The existing `:data:core:tafkir-learn-data` module exports the new artifact with Gradle `api`, allowing its existing consumers and dataset-aware factory methods to keep working without import changes. Tensor-dependent dataset and loader APIs remain in `tafkir-learn-data`, and its `api(project(":ml:tafkir-ml-autograd"))` dependency remains required. Existing generic sampler contract tests are retained in learn-data as integration coverage; a small standalone test suite was added to the new artifact. No runtime behavior or public FQCN was intentionally changed. CI/build verification is still required before treating the extraction as complete.


## Primitive-array balancing samplers moved (2026-12-22)

Moved `ClassBalancedBatchSampler`, `StratifiedBatchSampler`, and `MultiLabelBalancedBatchSampler` into `:data:core:tafkir-learn-sampling`. Their contracts accept primitive label arrays, copy and validate their inputs, and return sampled dataset row indices; none requires a tensor or dataset object. The existing `SamplerFactories` remains in `tafkir-learn-data` as an adapter and continues to construct these same public classes. The flattened multi-label constructor was made public because package-private access does not cross a Gradle artifact boundary, while preserving its signature and behavior.

Added `BalancedSamplingContractsTest` in the standalone module for output counts, deterministic class-balanced sampling, no-replacement uniqueness, multi-label matrix support, and dataset-size validation. Existing learn-data integration tests remain in place. The sampling artifact still has no Aljabr/autograd dependency; `tafkir-learn-data` retains its `api` dependency on both the sampling artifact and autograd. Compile/test verification is pending CI.


## Stage 4 implementation status (2026-12-26)

Implemented on the Stage 4 branch:

- Changed `TensorDataLoaderRuntime` to call `GenericBatching` directly for batch counts, epoch indices, and fixed-size batch construction. The algorithms remain single-sourced in the tensor-independent helper.
- Removed the package-private `TensorBatching` class, which only forwarded each operation to `GenericBatching` and had no independent tensor behavior.
- Changed `TensorDataLoaderBuilderSupport` to use `SamplerFactories` and `SequenceLengthSupport` directly instead of routing sampler construction and tensor sequence-length extraction through public `DataLoader` static compatibility methods.
- Kept public `DataLoader` factories and builder methods unchanged; no public FQCN or method signature was intentionally changed.

This is a dependency-direction cleanup within the existing `tafkir-learn-data` artifact. It does not extract the tensor loader runtime or builder into a separate artifact: they still depend on `DataLoader.TensorDatasetAdapter`, `DataLoader.CollateFn`, `DataLoader.Batch`, and `GradTensor`. The autograd `api` dependency must remain until those public contracts are separated and generic-only/tensor-enabled compile fixtures pass.

Validation: this change is behavior-preserving delegation cleanup. CI and the full data-module test suite are still required; no local Gradle build was run in this editing session.
