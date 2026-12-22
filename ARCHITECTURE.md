# Tafkir Architecture & Ecosystem Boundaries

## 1. Executive Summary & Vision

**Tafkir** is the dedicated **Machine Learning Training, Neural Modeling, and Fine-Tuning framework** in pure Java. It forms the training pillar of the Wayang ML stack, working symbiotically with **Aljabr** (foundation tensor engine & hardware backends) and **Aqli** (production inference runtime).

```
┌────────────────────────────────────────────────────────────────────────┐
│                          Wayang Platform                               │
│                   Agentic AI & Workflow Orchestration                  │
├───────────────────────────────────┬────────────────────────────────────┤
│              Tafkir               │               Aqli               │
│   (Training & Model Development)  │    (Inference & Serving Runtime)   │
│  • Dataset & DataLoader Pipelines │  • High-throughput Token Generation│
│  • Neural Network Modules & Blocks│  • GGUF / ONNX / LiteRT Runners    │
│  • Autograd Graph Tape Execution  │  • Paged KV Cache & Batching       │
│  • Optimizers (Adam, SGD, RMSprop)│  • Continuous Batch Scheduler      │
│  • Loss Functions & Schedulers    │  • Model Database & Panache Repo   │
│  • Quantization-Aware Training    │  • Local SDK & REST/gRPC Serving   │
├───────────────────────────────────┴────────────────────────────────────┤
│                       Aljabr Foundation                           │
│  • Tensor, Autograd, Optimizer & Numerical Primitives                  │
│  • Model Foundations, Operators & Backend Provider SPIs                │
│  • CPU / Vector / Metal / CUDA execution foundations                   │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Platform Comparison & Separation of Concerns

| Concern | Aljabr | Tafkir | Aqli |
| :--- | :--- | :--- | :--- |
| **Primary Role** | Compute engine & Hardware backends | Training & Model Development | Production Inference & Serving |
| **Python Ecosystem Analog** | PyTorch C++/LibTorch / CUDA / Metal | PyTorch Lightning / TorchVision / Keras | vLLM / TensorRT-LLM / llama.cpp server |
| **Maven Group ID** | `tech.kayys.aljabr` | `tech.kayys.tafkir` | `tech.kayys.aqli` |
| **Java Package** | `tech.kayys.aljabr.*` | `tech.kayys.tafkir.*` | `tech.kayys.aqli.*` |
| **Hardware Execution** | ✅ Implements native/SIMD/GPU kernels | ❌ Delegates to Aljabr backends | ❌ Delegates to Aljabr & runners |
| **Autograd & Gradients** | Owns tensor/autograd primitives and gradient semantics | Composes Aljabr differentiation in training workflows | Uses inference execution; no training-autograd ownership |
| **Quantization** | Low-level quantization primitives and kernels | QAT and adaptation workflows | Runtime/model deployment quantization where supported |
| **Model Registry** | Basic metadata SPI | Dataset loaders, training checkpoints | Distributed model storage, cache, Panache |

---

## 3. End-to-End Workflow: Train → Export → Serve

The canonical dataflow across the three platforms is:

```
[Datasets / DataLoaders]
         │
         ▼
[Tafkir Training Loop] ──(backprop)──► [Aljabr Compute Backends]
         │
         ▼
   (Trained Weights)
         │
         ▼
[Model Exporter] ────────► [Export to SafeTensors / GGUF / ONNX]
                                       │
                                       ▼
                       [Aqli Production Serving Engine]
                                       │
                                       ▼
                         [High-Throughput User APIs]
```

```java
// 1. Train model in Tafkir
TafkirTrainer trainer = new TafkirTrainer(
    myModel,
    new TafkirCrossEntropyLoss(),
    new TafkirAdam(myModel.parameters(), 0.001f),
    100
);
trainer.fit(trainLoader, valLoader);

// 2. Export weights
ModelExporter.export(trainer.getModel(), Path.of("checkpoints/model.safetensors"));

// 3. Serve in production with Aqli
// Aqli loads model.safetensors via SafeTensorsRunner and serves at line-rate.
```

---

## 4. Module Taxonomy

### `data/` — Data Ingestion & Transformation
* `data/core/tafkir-learn-data`: Canonical training data API in `tech.kayys.tafkir.train.data`, including datasets, loaders, samplers, batching, and multimodal dataset support.
* `tech.kayys.tafkir.ml.data` is a deprecated compatibility namespace. `DatasetAdapters` bridges legacy datasets to and from the canonical `train.data.Dataset`; new capabilities belong in the canonical namespace.
* The current artifact still exposes `GradTensor` through `Dataset.Sample` and tensor-specific `DataLoader` APIs. Its autograd dependency is therefore intentionally exported with Gradle `api` (not hidden as `implementation`).
* Target artifact split: generic datasets, loaders, samplers, and transforms must compile without Aljabr autograd; tensor samples, tensor datasets, collation, padded batches, and tensor loader builders belong in a separate Aljabr integration artifact. Do not remove the current dependency until those public contracts and their consumers have migrated.

#### Tensor/autograd coupling inventory

The current boundary is broader than a single sample record:

| Surface | Current coupling | Migration direction |
|---|---|---|
| `Dataset.Sample` | Public record contains input and label `GradTensor` values | Introduce a dedicated tensor sample type; retain the nested record only as a deprecated compatibility bridge |
| `DataLoader<T>` | Generic iteration and mapping coexist with tensor builders, tensor collators, tensor dataset factories, and tensor-specific metrics | Keep generic loader behavior in the generic API; move tensor factories/collation and tensor result types behind an optional integration |
| `DataLoader.Batch` / `PaddedBatch` | Public result containers hold `GradTensor` values, masks, and lengths | Relocate to the tensor integration and expose adapters for existing callers |
| `TensorDataLoaderBuilderSupport` | Builder methods accept `GradTensor[]` length extractors and tensor datasets | Move with the tensor loader builder |
| `TensorDatasetSupport` / `TensorDatasetSamples` | Store, split, and materialize arrays of `GradTensor` | Move with tensor datasets |
| `TensorCollators`, `TensorBatchCollator`, `TensorBatching` | Stack, pad, mask, and validate tensor batches | Move with tensor collation; keep generic batch materialization separate |

A first compatibility-preserving migration step now exists: `tech.kayys.tafkir.train.data.tensor.TensorSample` is the preferred explicit tensor sample contract, `Dataset.Sample` remains deprecated and converts in both directions, and the tensor-package `TensorDataLoaders` facade provides builder, basic loader factory, and sample-collation entry points. The facade delegates to existing `DataLoader` implementations so there is still one source of behavior; legacy `DataLoader` tensor methods remain available. This is an API/package migration seam, not yet an artifact or implementation split: both APIs still ship from `tafkir-learn-data` and still require the autograd API dependency. The `TensorBatch` and `PaddedTensorBatch` contracts now validate independently through the shared tensor validation rules; their legacy conversion methods are explicit compatibility bridges rather than the construction/validation path. This reduces their coupling to the nested `DataLoader` records but does not remove the `GradTensor` dependency or complete the optional integration split. The tensor-package collation path now builds `TensorBatch` and `PaddedTensorBatch` directly from `TensorSample` values through `TensorDataLoaders.tensorBatchCollate()` and `tensorPaddedBatchCollate(...)`; legacy `batchCollate()` remains available for callers that require `DataLoader.Batch`. Legacy sample, pair, and padded collators delegate to the same tensor-package implementation so stack/padding behavior is not duplicated. This is an implementation seam within the existing artifact, not yet a separate Gradle integration module.

The generic `DataLoader<T>` currently shares one public class with tensor-specific static APIs and nested result types. Do not declare the artifact tensor-independent until that public surface has been split, not merely until generic methods stop importing `GradTensor`.

#### Safe extraction sequence

1. Add dedicated tensor types and a separately buildable Aljabr integration module; keep existing public nested types as deprecated adapters.
2. Move tensor dataset storage, tensor collation, padded batches, tensor-specific sampling extractors, and tensor loader builders behind that module.
3. Keep generic `Dataset<T>`, generic `DataLoader<T>`, generic samplers, and generic transforms free of Aljabr/autograd imports.
4. Migrate Tafkir trainer, NLP/model integrations, examples, and downstream callers to the new tensor integration API.
5. Add a consumer compile test that depends only on the generic data artifact and another that opts into the tensor integration.
6. Only then change the generic artifact dependency graph and consider a major-version removal of deprecated nested tensor APIs.

### `models/` & `ml/` — Training Composition and Legacy Model APIs

Aljabr is the source of truth for reusable neural computation: `Tensor`, autograd, `core.nn.NNModule`, `Parameter`, layers such as `Linear`, and optimizer algorithms. Tafkir must not grow a parallel implementation of those foundations.

The current `models/nn-core/tafkir-learn-nn` artifact is a legacy compatibility surface, not a second canonical neural framework. Its `NNModule`, `Parameter`, and `Linear` APIs expose `tech.kayys.tafkir.ml.autograd.GradTensor`, while the checked-in Tafkir autograd module has no `GradTensor` declaration. Aljabr already provides equivalent module/parameter/layer contracts on `tech.kayys.aljabr.core.tensor.Tensor`, including explicit backend and ownership semantics.

The repository also contains duplicate optimizer algorithms: Tafkir's `AdamW` and related classes mutate raw float arrays through the legacy parameter API, while Aljabr's `plugins/ml/aljabr-optim` already provides tensor-based optimizer implementations. Migrate consumers to Aljabr before retiring these Tafkir APIs; do not delete public types until internal and downstream consumers have been inventoried and compatibility/compile tests exist.

Tafkir-owned model-area code should be limited to genuinely training-specific composition, training-time model adaptation, experiment/model orchestration, and adapters that add behavior Aljabr does not own. Keep estimator, evaluation, metrics, and model-selection utilities only where they have independent training-oriented value.

- `models/nn-vision/tafkir-nn-cnn`, `models/nn-rnn/tafkir-nn-rnn`, and `models/nn-multimodal/tafkir-nn-multimodal`: audit each class for reusable computation already available in Aljabr; migrate or remove duplicated layers, retaining only training-specific orchestration/adapters.
- `ml/core/tafkir-ml-core`: retain estimator, metrics, and cross-validation utilities only after separating them from duplicate tensor/backend wrappers.

### Knowledge distillation

Knowledge distillation is a first-class Tafkir training capability, not an Aljabr tensor feature or an AQLI serving feature.

Ownership:
- **Aljabr** supplies tensor/autograd operations, model forward primitives, loss-compatible tensor operations, and optimizers. Tafkir must not reimplement tensor math or gradient execution.
- **Tafkir** owns teacher/student orchestration, distillation objectives and weighting, data flow, training lifecycle, teacher-output caching, evaluation, provenance, and checkpoint metadata.
- **AQLI** may serve a teacher for remote inference when explicitly integrated, but serving transport and production inference policy remain outside the core distillation module.

Module direction:
- Keep backend-neutral distillation contracts in the existing `training/api/tafkir-trainer-api` module and backend-specific tensor objectives in the existing optional `extensions/aljabr/tafkir-ml-aljabr` module. Do not introduce a parallel `tafkir-train-distillation` module unless a distinct responsibility emerges that cannot live cleanly in these existing boundaries. The current `DistillationStep` is a single-batch forward/objective primitive, not a trainer or epoch loop.
- Keep the first implementation logits-based. Do not create empty feature/attention/multimodal modules before their output contracts and gradient semantics are established.
- Keep feature, attention, embedding/relational, sequence-level, and multimodal objectives as composable future objective families. Use adapters/projections when teacher and student representations differ; do not assume equal architectures or hidden dimensions.
- Support teacher execution modes as explicit strategies: frozen in-process model, externally supplied teacher executor, and precomputed teacher outputs. Offline caching must include teacher identity/version, tokenizer or preprocessing identity, dataset provenance, output schema, and cache format version.
- A teacher is evaluation-only and must not accumulate gradients or receive optimizer updates. The student remains the only optimized model by default. Multi-teacher and self-distillation are later capabilities, not implicit behavior.

Initial logits objective contract:
- Accept teacher logits and student logits with validated compatible batch/class dimensions and an explicit reduction policy.
- Apply temperature-scaled log-softmax/probability semantics and KL divergence with the conventional temperature-squared scaling. Make the temperature finite and strictly positive.
- Combine distillation loss and optional supervised student loss with explicit, validated weights. Define whether weights are normalized or used as supplied; do not silently renormalize.
- Respect padding/ignore masks and make reduction semantics explicit. Test numerical values, temperature behavior, shape errors, masking, finite outputs, and student-only gradient flow.
- Treat teacher logits as detached targets. Verify teacher gradients remain absent and student gradients are non-zero for a non-degenerate test case.

Trainer integration:
- Reuse the existing canonical trainer and optimizer lifecycle where possible. A distillation trainer should not fork checkpointing, scheduling, metrics, gradient accumulation, or failure handling.
- A source audit found an additional foundational inconsistency: `NNModule`, `TrainerBatchRuntime`, and trainer tests import/use `tech.kayys.tafkir.ml.autograd.GradTensor`, but the current `tafkir-ml-autograd` source tree contains no `GradTensor` declaration. Its `TafkirAutograd` helper instead accepts Aljabr `Tensor`, and the module build already exposes `aljabr-tensor`. GitHub's repository-wide code search also found no `GradTensor` declaration in the Andalus AI organization. Treat the actual resolved compile classpath and CI diagnostics as authoritative before designing an adapter; do not invent a `GradTensor` implementation or assume a cast/conversion exists. The likely strategic direction is to converge the canonical model/trainer contracts on Aljabr `Tensor`, but this requires a separately planned migration of `NNModule`, `Parameter`, optimizers, serialization, and trainer runtime—not a distillation-only patch.
- The current `NNModule`/canonical trainer path is primarily single-`GradTensor` output plus a `TrainingLossFunction(predictions, targets)` contract, while `DataLoader.Batch` carries one input tensor and one target tensor. That loss hook cannot independently receive student labels and teacher logits, nor can it express structured hidden-state/attention outputs. Do not overload the target tensor with an undocumented packed convention. The backend-neutral distillation contracts and Aljabr logits objective now exist, but they are not connected to the canonical trainer. There is also a concrete type-boundary mismatch to resolve: the legacy `CanonicalTrainer`/`TrainerBatchRuntime` currently consume Tafkir `GradTensor` and `NNModule`, whereas `AljabrLogitsDistillationObjective` consumes Aljabr `Tensor`. Do not add casts, duplicate tensor/autograd abstractions, or make the generic trainer depend on the optional Aljabr extension. The next integration seam must be a typed batch-step/objective strategy at `TrainerBatchRuntime` that can produce a student metric output plus a scalar loss, with an Aljabr adapter that invokes teacher and student execution through supported public Aljabr APIs. It must preserve zero-grad, finite checks, metrics, loss scaling, backward, gradient accumulation, optimizer stepping, validation/no-grad, throughput, failure recording, checkpointing, and scheduling. Keep the existing single-output `TrainingLossFunction` as the default compatibility path. Audit this extension point before implementing feature/attention losses; those require structured model outputs or a typed multi-output forward contract.
- Keep public configuration immutable and validated. Prefer builder/factory ergonomics, but expose objective contracts independently so custom objectives can be composed and tested without constructing a full training run.
- Record teacher/student identifiers, objective configuration, temperature, objective weights, tokenizer/preprocessing versions, and dataset/cache provenance in run metadata and checkpoints.

Current implementation status:
- The backend-neutral contracts live in `training/api/tafkir-trainer-api`: typed batch and output contracts, teacher/student executor interfaces, a generic objective contract, a single-batch orchestration step, and validated logits configuration. This API module remains free of tensor dependencies.
- The optional Aljabr integration also exposes `AljabrDistillation.logits(...)` as a concise factory for composing the teacher adapter, student forward function, and logits objective into a reusable single-batch `DistillationStep`. This is a developer-experience convenience only: it does not create an epoch loop, invoke backward/optimizer updates, or integrate with canonical trainer checkpoint/scheduler lifecycle. The caller owns the returned teacher/student output and loss tensors.
- The optional Aljabr integration in `extensions/aljabr/tafkir-ml-aljabr` now contains `AljabrTeacherExecutor`, which pauses Aljabr autograd recording around teacher forward execution, and `AljabrLogitsDistillationObjective`, which computes temperature-scaled KL divergence with batch-mean reduction and the conventional (T^2) multiplier. It can combine this with Aljabr cross-entropy on optional class-index targets.
- The objective currently accepts rank-two `[batch, classes]` logits only. It validates matching shapes and required supervised targets, borrows input tensors, and releases its intermediate tensors deterministically. Padding/ignore masks and token/sequence reductions are not implemented.
- The Aljabr integration now exports only the tensor and trainer API contracts. The CPU backend is test-scoped rather than a mandatory runtime dependency, so consumers can choose their own Aljabr backend.
- `TrainingLossFunction` now has a backward-compatible three-argument overload that receives `(predictions, targets, originalInputs)`, and `TrainerBatchRuntime` invokes it for both training and validation. This gives custom objectives access to the original inputs for auxiliary teacher passes without changing existing two-argument loss lambdas. It is only an extension point: it does not yet bridge the Aljabr `Tensor` objective to the trainer's `GradTensor` path, carry teacher outputs as typed batch data, or wire `DistillationStep` into canonical training.
- `DistillationStep` still performs teacher/student forward execution and objective evaluation only. Canonical distillation backward/update integration, optimizer/checkpoint/scheduler/metrics lifecycle tests, cache implementation, and a runnable end-to-end example remain outstanding.

Capability status: partial (logits objective, teacher no-recording adapter, and backward-compatible input-aware canonical loss hook implemented; end-to-end distillation training not yet integrated or validated). Do not claim full distillation training, mask support, feature/attention distillation, or multimodal distillation until the corresponding numerical, gradient, lifecycle, and example tests pass.

### `training/` — The Training Engine
* `training/api/tafkir-trainer-api`: Contracts for `Trainer`, `TrainingListener`, `EpochSession`, and callbacks.
* `training/loop/tafkir-trainer`: Main training loop engine supporting gradient accumulation and validation steps.
* `training/optim/tafkir-learn-optim`: Training-time optimizer orchestration, learning-rate schedules, and adaptation workflows where implemented. Reuse Aljabr optimizer primitives rather than creating a second optimizer engine.

### `runtime/` — Aljabr Integration & Compatibility
* `runtime/autograd/tafkir-ml-autograd`: Keep only Tafkir-specific integration/facade behavior that is still required by existing callers. Autograd graph execution and tensor differentiation are Aljabr responsibilities; do not grow a second engine here.
* `runtime/core/tafkir-distributed`: Data-parallel training primitives (DDP wrapper, gradient synchronization).

### `inference/quantization/` — Compression & Quantization
* `tafkir-quantizer-autoround`, `tafkir-quantizer-awq`, `tafkir-quantizer-gptq`, `tafkir-quantizer-turboquant`: Quantization algorithms and QAT tooling.

---

## 5. Architectural Boundary Enforcement

Tafkir enforces core architectural boundaries checked by `./scripts/check-boundaries.sh`:

1. **No Phantom Stub Directories**: Tafkir does not contain fake `backend/` or `stubs/` directories. All hardware compute is delegated to Aljabr.
2. **Strict Group ID Isolation**: All Tafkir modules are published exclusively under `group = "tech.kayys.tafkir"`. No module declares foreign groups (`tech.kayys.aljabr` or `tech.kayys.aqli`).
3. **Canonical Dependency Coordinates**: Tafkir modules depend on Aljabr via published snapshot coordinates (`tech.kayys.aljabr:aljabr-tensor:0.1.0-SNAPSHOT`, etc.), resolved automatically in local development via Gradle composite build substitution.
4. **Clean Decoupling from Aqli**: Tafkir does not bind directly to Aqli runtime internals, allowing both frameworks to evolve and release independently.


## 6. Data API migration policy

The training data API has two historical namespaces in the same artifact. They are not intended to become two separate data frameworks.

- Canonical API for new work: `tech.kayys.tafkir.train.data`.
- Legacy API: `tech.kayys.tafkir.ml.data`, deprecated for new use and retained during migration.
- Use `DatasetAdapters.fromLegacy(...)` to pass an existing legacy dataset into canonical training APIs, or `DatasetAdapters.toLegacy(...)` when an older integration still requires the legacy interface.
- The adapters are lazy views: they do not eagerly materialize or copy sample data. The caller remains responsible for the source dataset's lifetime and thread-safety.
- Consolidate duplicate implementations incrementally after checking in-repository consumers, public API compatibility, tests, and downstream modules. Compatibility code should delegate to canonical behavior; do not remove a legacy type until its usage and migration path are covered.
- The current data artifact still contains tensor-specialized APIs that reference Aljabr-backed tensor/autograd types. Do not remove the corresponding dependency until those specialized APIs have been separated from generic dataset contracts.
- New tensor-facing entry points live under `tech.kayys.tafkir.train.data.tensor`: `TensorSample`, `TensorBatch`, `PaddedTensorBatch`, and `TensorDataLoaders`. `TensorDatasets` provides the corresponding tensor-backed dataset factories and basic label/weight helpers. `TensorDatasetSplits` provides random, k-fold, repeated/group k-fold, and time-series split entry points. The dedicated batch records adapt to the existing nested `DataLoader.Batch` and `DataLoader.PaddedBatch` validation contracts; this is a compatibility seam, not a completed artifact split.


## Data API extraction audit (2026-12-09)

The detailed source inventory, compatibility constraint, and staged extraction sequence are maintained in [docs/architecture/TAFKIR_DATA_API_EXTRACTION_AUDIT.md](docs/architecture/TAFKIR_DATA_API_EXTRACTION_AUDIT.md). Stage 1 now places sampler-aware index planning and fixed-size batch mechanics in `GenericBatching`, routes `GenericDataLoaderRuntime` through that tensor-free helper, and makes the generic builder use `SamplerFactories` plus `GenericSequenceLengths`. `TensorBatching` delegates shared planning to `GenericBatching`. CI validation remains required. The current public `Dataset` and `DataLoader` classes still expose tensor/autograd types, so a simple Gradle dependency edit or source-file move would be incorrect. The audit also records that the conditional `:data:core:tafkir-train-data` alias does not currently point to an existing directory.

## Unified training capabilities

Tafkir provides supervised training, fine-tuning, knowledge distillation, and reinforcement learning as distinct workflows over shared data, lifecycle, evaluation, checkpoint, metrics, and provenance foundations. Do not collapse their inputs into a universal batch: supervised workflows consume input/target batches, distillation consumes teacher/student outputs and optional labels, and RL consumes environment transitions and workflow-specific rollout/replay data. Aljabr remains the source of truth for tensors, autograd, neural-network computation, and optimizer primitives; Tafkir owns training orchestration and workflow semantics; AQLI is optional serving/deployment integration only.

The detailed capability map, ownership, current maturity, and staged implementation sequence are maintained in [TAFKIR_TRAINING_CAPABILITIES.md](docs/architecture/TAFKIR_TRAINING_CAPABILITIES.md). The first RL API slice is backend-neutral and lives in training/api/tafkir-trainer-api under tech.kayys.tafkir.trainer.api.reinforcement. It defines environment, policy, action-decision, step, and transition contracts only; rollout/replay storage, return/GAE calculations, algorithms, and full trainer integration remain planned. Preserve terminated and truncated independently so terminal states and time-limit truncations have correct bootstrapping semantics.


#### Sequence-aware tensor sampling facade

`tech.kayys.tafkir.train.data.tensor.TensorSequenceSampling` is the preferred entry point for tensor-training sequence-length extraction, length bucketing, and token-budget batching. It delegates to the existing canonical sampler and sequence-length implementations, preserving deterministic seeds, validation, and legacy `DataLoader` APIs. This is a package/API migration seam only; it does not yet isolate the tensor API into a separate Gradle artifact or remove the autograd dependency.

#### Tensor data diagnostics facade

`tech.kayys.tafkir.train.data.tensor.TensorDataDiagnostics` provides the preferred tensor-training entry point for classification and multi-label distribution reports, distribution drift, and padding efficiency. It delegates to the existing `DataLoader`/diagnostics implementation and retains the existing report types. This is an API organization seam, not a separate artifact or an algorithm rewrite.


#### Standalone generic sampling artifact

The tensor-independent sampler contracts and primitive-array implementations are now published from `:data:core:tafkir-learn-sampling` (directory `data/core/tafkir-learn-sampling`). It owns `IndexSampler`, `BatchSampler`, sequential/random/subset/distributed/weighted samplers, length-bucket and token-budget samplers, and token-budget diagnostics. The public package and FQCNs remain `tech.kayys.tafkir.train.data`, so existing source imports remain stable. The artifact has no Aljabr or autograd dependency. `:data:core:tafkir-learn-data` exports it through Gradle `api` and retains dataset-aware factories, generic datasets/loaders, and all tensor-facing APIs. Its existing Aljabr/autograd API dependency is intentionally unchanged. This is a partial artifact extraction, not yet a tensor-independent generic data module.


## NN and optimizer consumer migration audit

The repository-grounded consumer inventory and staged migration plan for the legacy Tafkir NN and optimizer stacks is maintained in [NN_OPTIMIZER_CONSUMER_MIGRATION_AUDIT.md](docs/architecture/NN_OPTIMIZER_CONSUMER_MIGRATION_AUDIT.md). Read it before changing or removing `tafkir-learn-nn`, `tafkir-learn-optim`, their compatibility aliases, or the trainer's optimizer integration. The audit records direct Gradle consumers and explicitly marks source/downstream scans and build validation as incomplete.


The generic sampling artifact also owns the primitive-array balancing strategies: `ClassBalancedBatchSampler`, `StratifiedBatchSampler`, and `MultiLabelBalancedBatchSampler`. They operate on copied primitive label arrays and return sampled row indices; they do not require a Tafkir dataset, tensor, or model. The flattened multi-label constructor is public so the existing package-level dataset factory can continue adapting to it across the Gradle module boundary.
