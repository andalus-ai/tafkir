# AGENTS.md — Tafkir contributor guidance

## Product vision and ownership

Tafkir is the training, fine-tuning, adaptation, and evaluation layer of the Java-first AQLI + Aljabr + Tafkir AI/ML ecosystem. The shared product-level direction is documented in the [Triad Ecosystem Vision](https://github.com/andalus-ai/aqli/blob/main/docs/architecture/TRIAD_ECOSYSTEM_VISION.md).

The ecosystem aims to provide practical Java capability coverage for workflows commonly assembled from PyTorch, Hugging Face Transformers, scikit-learn, training toolkits, and inference servers. This is a strategic target, not a claim of complete or drop-in parity. Track actual support and maturity explicitly.

Tafkir owns:
- Training loops, trainer orchestration, training lifecycle, and experiment/run workflows.
- Fine-tuning, adaptation, quantization-aware training, and other training-time workflows where implemented.
- Dataset, data-loader, batching, sampling, and training-time preprocessing pipelines.
- Evaluation and training-oriented metrics/workflows.
- Training CLI, scripting, and notebook/Jupyter integration where provided.
- Export and handoff of portable model artifacts for downstream use.

Keep these boundaries explicit:
- **Aljabr** owns reusable computation: tensors, numerical semantics, operators/kernels, model foundations, autograd/optimizer primitives, backend/provider SPIs, formats, and reusable ML algorithms. Tafkir should consume Aljabr APIs rather than maintain duplicate tensor/backend implementations.
- **AQLI** owns inference serving: request execution, model serving lifecycle, scheduling, streaming, deployment, SDK/API serving, and production operations. Tafkir must not become an AQLI training mode or own production inference-serving policy.
- Tafkir must not require AQLI internals to train, fine-tune, or evaluate models.
- Aljabr must not depend on Tafkir. Tafkir may depend on published Aljabr APIs; avoid circular dependencies and sibling-repository implementation coupling.

## Consumption modes and developer experience

The same Tafkir training APIs and artifacts should be usable through:
- Embedded Java libraries in applications and research programs.
- Java SDK-style APIs and ordinary Java entry points.
- CLI workflows for training, evaluation, and artifact operations.
- JBang and repeatable Java scripts for experiments, automation, and CI.
- JShell/Jupyter/JVM notebook workflows where supported.
- Automated training jobs and production pipelines that hand off artifacts to AQLI.

These are entry points over shared APIs, not separate training implementations. Do not make a notebook, CLI, or script the exclusive owner of a capability. Keep examples runnable against published artifacts where practical.

## Architecture and implementation rules

- Reuse Aljabr's stable public tensor, model, autograd, optimizer, operator, and backend contracts wherever they satisfy Tafkir's needs.
- Do not implement foundational `NNModule`, `Parameter`, `Linear`, other reusable neural layers, or optimizer algorithms in Tafkir when Aljabr already supplies the corresponding public contract. The existing `tafkir-learn-nn` and `tafkir-learn-optim` surfaces are legacy migration targets: first map all internal/downstream consumers, validate Aljabr parity and compile fixtures, then provide bounded deprecated adapters or remove the duplicate implementation in a planned breaking release.
- Treat the `GradTensor`-based Tafkir model/optimizer stack as unresolved legacy code: no `GradTensor` declaration is present in the checked-in Tafkir autograd source tree. Do not add wrappers/casts or make further features depend on it; resolve the actual compile classpath and migrate the canonical model/trainer boundary to Aljabr `Tensor` through supported APIs.
- Keep training-specific orchestration and lifecycle in Tafkir; do not push it into Aljabr merely to share implementation.
- Keep request-serving, online scheduling, inference sessions, streaming transport, and production deployment policy in AQLI.
- Use typed, versioned contracts for datasets, training configuration, evaluation, checkpoints, and exported artifacts. Avoid permanent untyped parameter maps.
- Keep optional integrations optional; a basic training or evaluation workflow must not pull in AQLI serving infrastructure.
- Preserve portable artifact formats and document compatibility requirements for the Aljabr model APIs and AQLI runtime.
- Maintain explicit capability status: implemented, partial, experimental, planned, or unsupported. An API or module declaration alone does not prove working training support.
- Back capability claims with correctness tests, runnable examples, documented data/model/backend constraints, and reproducible benchmarks where relevant.
- Inspect actual Gradle modules and current implementations before creating or renaming module boundaries. Proposed architecture is a target, not evidence that a module exists.
- Keep public APIs independently consumable and document JDK, dependency, device, and native-runtime requirements.
- For every `java-library` module, declare dependencies that appear in public method signatures, super types, annotations, or exposed generic bounds with Gradle `api`, not `implementation`. Verify this with a downstream compile fixture; do not use `api` to mask a missing type declaration or unresolved compile classpath.

## Data foundation and API consolidation

- The data module currently contains overlapping APIs in `tech.kayys.tafkir.ml.data` and `tech.kayys.tafkir.train.data`. Treat this as a migration/consolidation issue, not as two intentionally independent data frameworks.
- Prefer `tech.kayys.tafkir.train.data` for new training-pipeline integrations because the canonical trainer consumes its `DataLoader.Batch` contract and it contains the broader training-oriented data capabilities. The legacy `tech.kayys.tafkir.ml.data` package is deprecated for new use; use `DatasetAdapters.fromLegacy(...)` or `DatasetAdapters.toLegacy(...)` for incremental migration. Do not add new public features to the legacy package.
- Before removing, relocating, or changing either package, inspect public API usage across the repository, tests, examples, Gradle module dependencies, and downstream integration points. Preserve source/binary compatibility where practical with deprecated adapters or forwarding facades; document any unavoidable breaking change.
- Consolidate shared algorithms and validation rules into one implementation. Compatibility packages should delegate to the canonical implementation rather than copy/paste it. The new `DatasetAdapters` are a migration bridge, not a reason to retain duplicate algorithms indefinitely. Do not create a third dataset namespace.
- Keep generic data abstractions independent of model execution and gradient computation where possible. Tensor-specific batches, collation, and adapters may live in an Aljabr-facing integration boundary; do not let generic dataset loading require autograd merely because a specialized tensor batch type currently uses `GradTensor`.
- Current constraint: `train.data.Dataset.Sample` and public tensor APIs on `train.data.DataLoader` expose `GradTensor`. Therefore `tafkir-learn-data` currently needs a transitive autograd API dependency; its Gradle declaration must use `api`, not `implementation`, until the tensor contracts are extracted.
- Target separation: keep generic `Dataset<T>`, generic `DataLoader<T>`, samplers, and generic transforms in a tensor-independent artifact/package. Move `GradTensor`-specific sample records, tensor datasets, collators, padded batches, and tensor loader builders into a separately consumable Aljabr integration artifact. Preserve adapters during migration, and remove the autograd dependency from the generic artifact only after compile-time API checks and downstream tests pass.
- New tensor sample code should use `tech.kayys.tafkir.train.data.tensor.TensorSample`; use `TensorDataLoaders.tensorBatchCollate()` and `tensorPaddedBatchCollate(...)` for the canonical tensor-package batch contracts. `TensorDataLoaders.batchCollate()` remains a legacy `DataLoader.Batch` compatibility adapter. Use `TensorDataLoaders.builder(...)` for the current tensor-loader builder facade. Legacy `DataLoader` sample, pair, and padded collation entry points must delegate to the tensor-package collation implementation; do not maintain parallel stack/padding algorithms. The new `TensorDataLoaders` facade delegates to existing `DataLoader` implementations and is an incremental package boundary, not an implementation or artifact split. `Dataset.Sample` and the old `DataLoader` tensor entry points remain available for compatibility; do not remove them or claim the module is autograd-independent yet. The `TensorBatch` and `PaddedTensorBatch` contracts validate directly through shared tensor validation rules rather than constructing legacy nested records; their explicit conversion methods remain compatibility bridges. Continue consolidating tensor behavior behind the tensor package without duplicating validation or changing the current dependency graph until separate compile fixtures pass.
- The current coupling includes more than `Dataset.Sample`: `DataLoader<T>` mixes generic iteration with tensor builders, factories, collators, and nested tensor result types; `TensorDataLoaderBuilderSupport`, `TensorDatasetSupport`, `TensorDatasetSamples`, and tensor collation helpers also depend on `GradTensor`. Consult the inventory and staged extraction sequence in `ARCHITECTURE.md` before moving these APIs.
- Do not create another parallel generic Dataset/DataLoader API. Extract the existing canonical contracts and preserve old tensor entry points as deprecated adapters; generic and tensor consumers must have separate compile-time dependency tests before the GradTensor dependency is removed.
- Keep data loading lazy and bounded where appropriate. Make sampling, shuffling, splitting, and epoch behavior reproducible from explicit seeds/state. Test empty/small datasets, invalid indices/configuration, partial batches, deterministic epoch behavior, and resource cleanup for streaming sources.
- Multimodal dataset support must preserve modality alignment and metadata. Avoid duplicating audio/image/video decoding or preprocessing already owned by Aljabr or shared ecosystem libraries; use explicit adapters.

## Knowledge distillation

- Treat knowledge distillation as a Tafkir-owned training workflow. Aljabr owns tensor/autograd math and optimizer primitives; Tafkir owns teacher/student orchestration, objectives, weighting, data flow, evaluation, caching, and provenance; AQLI is optional teacher-serving integration only.
- Audit the canonical trainer and model-output contracts before adding a distillation trainer. Reuse existing training lifecycle, optimizer, checkpoint, metric, and failure-handling infrastructure; do not fork a second training runtime.
- The backend-neutral API foundation now lives in `training/api/tafkir-trainer-api` (`DistillationBatch`, `DistillationOutputs`, `TeacherExecutor`, `StudentExecutor`, `DistillationObjective`, `DistillationStep`, and `LogitsDistillationConfig`). Keep this API tensor-independent; implement numerical objectives and autograd behavior in the Aljabr integration. The current step is forward/objective orchestration only, not a complete training loop.
- `TrainingLossFunction` retains its two-argument functional method and now offers a backward-compatible `compute(predictions, targets, originalInputs)` overload. `TrainerBatchRuntime` calls the overload for both train and validation; existing two-argument lambdas continue to delegate unchanged. Use this hook when an objective needs original inputs for an auxiliary teacher pass, but do not mistake it for complete typed distillation integration: it does not bridge Aljabr `Tensor` to trainer `GradTensor`, carry structured teacher outputs in `DataLoader.Batch`, or invoke the generic `DistillationStep` lifecycle.
- Before implementing a trainer adapter, verify the canonical autograd type on a clean checkout: `NNModule` and `TrainerBatchRuntime` currently reference `tech.kayys.tafkir.ml.autograd.GradTensor`, but no declaration exists in the checked-in `tafkir-ml-autograd` source tree; meanwhile `TafkirAutograd` and the module's declared Aljabr dependency use `tech.kayys.aljabr.core.tensor.Tensor`. Do not add a guessed wrapper, cast, or conversion. Resolve the compile classpath/CI evidence and plan the broader model/optimizer/serialization migration if Aljabr `Tensor` is the canonical type.
- Do not pack teacher logits, supervised labels, and other meanings into an undocumented tensor convention. The next integration must define the typed batch/model-output bridge and connect its differentiable student loss to the canonical optimizer/checkpoint/scheduler/metrics lifecycle.
- Implement logits distillation first. Validate teacher/student tensor dimensions, finite positive temperature, objective weights, reduction, masks/ignore indices, and temperature-squared KL scaling. Never silently normalize user-supplied objective weights.
- The current Aljabr bridge is `extensions/aljabr/tafkir-ml-aljabr`. Keep its Aljabr tensor dependency and Tafkir trainer API dependency as public API dependencies, but do not make a concrete CPU backend a mandatory runtime dependency; backend providers should remain consumer-selected.
- Use Aljabr's `AutogradContext.pauseRecording()` for in-process teacher inference. Do not mutate teacher parameter `requiresGrad` flags as a shortcut for freezing the teacher. The supplied teacher forward function must still put the model in evaluation mode, and teacher parameters must remain outside the student optimizer.
- `AljabrLogitsDistillationObjective` currently supports only rank-two `[batch, classes]` logits and batch-mean KL with (T^2) scaling. It optionally combines class-index cross entropy. It does not yet support padding/ignore masks, token-level sequence reductions, feature/attention outputs, or multimodal outputs; do not advertise those capabilities.
- Treat tensor ownership as part of every objective contract. Input logits and labels are borrowed; newly created intermediate tensors must be released deterministically; the returned loss tensor is owned by the caller. Preserve student autograd recording throughout the student forward and objective calculation.
- Teacher outputs must be detached/evaluation-only. The teacher must not accumulate gradients or receive optimizer updates; verify this with gradient-isolation tests. The student must receive gradients for a non-degenerate objective.
- Keep objective contracts independently testable and composable. Do not add placeholder feature/attention/multimodal APIs until structured model outputs, layer mapping, projection, and gradient semantics are defined.
- Support different teacher/student architectures through explicit output adapters; do not assume identical hidden sizes, vocabularies, tokenizers, or sequence lengths.
- Any offline teacher-output cache must be versioned and tied to teacher identity, tokenizer/preprocessing identity, dataset provenance, output schema, and cache format. Avoid unbounded in-memory caches.
- Record teacher/student identity and distillation configuration in run metadata/checkpoints. Distinguish planned, partial, experimental, and implemented capabilities in documentation and examples.
- Add runnable examples and numerical/gradient tests before claiming support. Validate both objective math and integration with the canonical trainer.

## JDK and Java API policy

- The strategic target for Tafkir is JDK 28, aligned with the wider Aljabr/AQLI ecosystem. Update toolchains, compiler plugins, CI matrices, and documentation deliberately and consistently; do not claim JDK 28 support until the full build and supported workflows pass on that JDK.
- Use modern Java features when they improve correctness, performance, memory behavior, or API clarity. Prefer ordinary stable Java APIs for public contracts.
- Treat preview APIs (including Valhalla value-object features where previewed) and the Vector API according to their actual JDK status. Isolate preview/incubator usage behind internal implementation boundaries, enable it only in the required modules/tasks, and provide a practical fallback when a capability is optional.
- Do not introduce value classes, vectorization, FFM, or native access speculatively. Benchmark representative workloads and verify semantic equivalence before adopting specialized paths.
- Keep Gradle, Kotlin, annotation processors, test tooling, and publishing plugins compatible with the selected JDK. A toolchain declaration alone is not proof that the complete build supports that JDK.

## Change validation and migration discipline

- Make architecture changes in small, reviewable steps. Avoid broad package renames, mass deletion, or module reshaping without a usage inventory and migration plan.
- For a data API consolidation, run the data module's full test suite and compile dependent trainer, preprocessing, multimodal, and integration modules. Add parity tests where compatibility adapters delegate to the canonical implementation.
- For changes to Aljabr-facing tensor/autograd/optimizer integration, validate numerical correctness and gradient/state semantics against Aljabr contracts; compilation alone is insufficient.
- Keep docs, examples, and API signatures synchronized. Prefer updating existing architecture and training docs over creating parallel documents that describe the same system.
- Report exactly what was changed and tested. If the repository cannot be built or tested in the available environment, state that limitation instead of implying validation succeeded.

## Cross-project acceptance criteria

- Tafkir can train/adapt/evaluate using Aljabr foundations without depending on AQLI internals.
- Training outputs are portable and can be consumed through Aljabr model APIs and deployed through AQLI where the format/model/backend combination is supported.
- The same training semantics are available through relevant Java, CLI, script, and notebook entry points.
- Aljabr remains independent of Tafkir; AQLI's ordinary inference path remains independent of Tafkir.
- Documentation distinguishes demonstrated capability from roadmap intent and records limitations honestly.

## Shared memory and zero-copy consumption

- Aljabr owns the memory-store and borrow/lease contract. Tafkir must not invent a parallel allocator or depend on Aljabr provider implementation internals beyond explicitly optional provider modules.
- When a provider exposes memory through `MemoryStoreLease`, keep the lease open for the entire period in which Java code, FFM downcalls, or native code can access the borrowed segment. Close it deterministically with try-with-resources after the final access.
- Never retain a `MemorySegment` obtained from a lease after that lease closes. Do not pass the segment to asynchronous work unless the lease lifetime is transferred and managed for that work.
- Do not use the legacy unleased `getZeroCopy(...)` API for new code. Prefer a provider capability such as `BorrowableMemoryStore`; if a provider cannot guarantee the borrow lifetime, copy into caller-owned memory and describe that copy honestly.
- A memory-store borrow is not a checkpoint, durable artifact, dataset store, or training-state persistence mechanism. Tafkir owns checkpoint lifecycle and should use portable filesystem/object-store artifact formats for durable training outputs.
- Keep native LibTorch execution tests separate from portable memory-contract tests. Do not catch broad runtime exceptions and report the test as successful; explicitly skip native tests when their required native runtime is not provisioned.


## Data API extraction audit

- The current repository-grounded data API extraction inventory and staged migration plan are maintained in [TAFKIR_DATA_API_EXTRACTION_AUDIT.md](docs/architecture/TAFKIR_DATA_API_EXTRACTION_AUDIT.md). Read it before moving data classes, changing the `:data:core:tafkir-learn-data` dependency graph, or creating a replacement data artifact.
- Treat the audit as a source snapshot, not proof of a complete downstream consumer scan or passing build. Refresh it when source/module boundaries change.
- In particular, `Dataset.Sample`, `DataLoader.Batch`, `DataLoader.PaddedBatch`, `DataLoader.TensorDatasetAdapter`, and tensor builders remain part of the public coupling. Generic and tensor runtimes now call `GenericBatching` directly; the redundant package-private `TensorBatching` pass-through has been removed. The tensor builder calls `SamplerFactories` and `SequenceLengthSupport` directly instead of routing through `DataLoader` static compatibility methods. These are internal dependency cleanups, not an artifact split: tensor builder/runtime contracts still expose `GradTensor` and `DataLoader` nested types. A generic-only artifact must not expose Aljabr/autograd types.
- New tensor-specific code should prefer `train.data.tensor.TensorSample`, `TensorBatch`, `PaddedTensorBatch`, and `TensorDataLoaders`. For tensor-backed dataset creation and basic label/weight helpers, prefer `train.data.tensor.TensorDatasets`. The nested `Dataset.Sample`, `DataLoader.Batch`, and `DataLoader.PaddedBatch` contracts remain compatibility APIs; do not remove or change them as part of this incremental extraction.
- The current `:data:core:tafkir-train-data` settings entry is conditional; the corresponding `data/core/tafkir-train-data` directory is not present in the audited main tree. Do not treat it as an existing module.

## Distillation trainer integration

- For the Aljabr logits path, use `AljabrDistillation.logits(teacherForward, studentForward, config)` to compose the no-recording teacher adapter and trainable student forward into a reusable `DistillationStep`. This is a single-batch convenience factory only; it does not own backward, optimizer updates, checkpointing, scheduling, or epoch lifecycle. The caller owns and releases the output/loss tensors. The teacher forward function remains responsible for evaluation mode, and teacher parameters must stay outside the student optimizer.
- The generic distillation contracts and Aljabr logits objective are not, by themselves, an end-to-end training implementation.
- Before wiring distillation into the canonical trainer, resolve the concrete `GradTensor` (legacy trainer) versus Aljabr `Tensor` (distillation extension) boundary through supported public APIs. Do not cast, unwrap internal storage, duplicate autograd, or add the optional Aljabr extension as a dependency of the generic trainer.
- Add a typed batch-step/objective seam at `TrainerBatchRuntime`; keep the existing `TrainingLossFunction(predictions, targets)` as the default compatibility path. The new seam must return a scalar loss and a student output suitable for existing metrics, while accepting distinct inputs, optional supervised targets, and teacher outputs.
- Reuse the existing canonical lifecycle: zero-grad, finite checks, loss validation/scaling, backward, gradient accumulation, optimizer step, validation/no-grad, metrics, throughput, failure handling, checkpointing, and scheduling. Do not create a parallel trainer.
- Make ownership explicit for teacher/student outputs and loss tensors on success and failure paths. Test teacher gradient isolation, student gradient propagation, cleanup on exceptions, and validation behavior before exposing a public high-level API.
- Capability status remains partial until the Aljabr objective is executed through the canonical trainer in an end-to-end test and a runnable Java example.

## Reinforcement learning

- Treat reinforcement learning as a first-class Tafkir training workflow. Tafkir owns environment interaction contracts, policies, action selection metadata, transitions, rollout/replay orchestration, returns/advantages, algorithm implementations, evaluation, and training lifecycle. Aljabr owns tensor math, autograd, neural-network execution, and optimizer primitives. AQLI may execute/deploy a trained policy but is not required by the RL training core.
- Keep the initial RL API backend-neutral and independent of Aljabr tensors. The contracts in training/api/tafkir-trainer-api/.../reinforcement define Environment, EnvironmentStep, Policy, PolicyContext, ActionDecision, and Transition. They are interaction contracts, not an implemented trainer or algorithm suite.
- Preserve the distinction between terminated and truncated: either ends collection for the episode, but a time-limit truncation may bootstrap from the final observation while a true terminal state must not. Never collapse these flags into a single done value in canonical storage.
- Keep environments and actions generic Java types. Do not require Gymnasium, Python, AQLI, or an Aljabr backend for the core API. External environment adapters are optional integrations.
- Keep on-policy rollouts (for example PPO/A2C) distinct from off-policy replay (for example DQN/SAC/TD3). Share transition semantics and sampling primitives where appropriate, but do not force both storage lifecycles into one oversized buffer abstraction.
- Capture log-probability and value estimates at action-selection time when available; these are required for correct policy-gradient updates and must not be reconstructed from a changed policy later. Evaluation policies may omit these statistics.
- Require explicit reproducibility inputs for policy decisions, environment reset, and sampling. Future vectorized/asynchronous collection must preserve per-environment episode boundaries and deterministic seed derivation.
- Implement algorithms incrementally. Start with an end-to-end on-policy reference (PPO, after rollout/return/GAE contracts) and a small discrete-action baseline (REINFORCE or DQN); do not add empty algorithm modules or claim algorithm support from API types alone.
- Keep language-model/agent reinforcement learning (PPO/GRPO/RLOO, preference optimization, reward modeling, KL/reference-policy handling, grouped generations) as an adapter/workflow over token/sequence-level contracts. Do not force token generation into the classic scalar-action environment API.
- Capability status for the current step: partial foundation API only. No rollout store, replay buffer, return/GAE calculator, algorithm, optimizer integration, environment adapter, or complete RL trainer is claimed yet.


### Tensor sequence sampling migration seam

- New tensor-training code should use `tech.kayys.tafkir.train.data.tensor.TensorSequenceSampling` for sequence-length extraction, length-bucket sampling, and token-budget batching.
- The facade delegates to the canonical `DataLoader` implementation; do not duplicate sampling algorithms or remove compatibility methods from `DataLoader` in this migration step.
- These APIs remain in `tafkir-learn-data` and retain the current Aljabr/autograd dependency. A package-level facade is not evidence of an independent tensor integration artifact.

- Use `tech.kayys.tafkir.train.data.tensor.TensorDataDiagnostics` for new tensor-training classification, multi-label, distribution-drift, and padding-efficiency diagnostics. It delegates to canonical `DataLoader` diagnostics; preserve the existing methods and report types for compatibility.


### Sampler extraction boundary

- Treat index-based and primitive-array samplers as generic data infrastructure, not Aljabr/tensor functionality.
- Keep `IndexSampler`, `BatchSampler`, and sampling algorithms free of `GradTensor`, `Dataset.Sample`, and tensor batch types.
- Keep dataset-aware sequence-length overloads as adapters until the generic `Dataset` contract is tensor-free.
- Keep `Dataset` and `DataLoader` in `tafkir-learn-data`; tensor-independent sampler contracts and primitive-array implementations now live in `:data:core:tafkir-learn-sampling` while preserving their public FQCNs. Dataset-aware factory overloads remain in `tafkir-learn-data`.
- Keep the Aljabr autograd dependency as `api` until all public API leakage—including `Dataset.Sample` and `DataLoader` tensor members—is removed through an explicit compatibility migration.
- Validate sampler parity for deterministic seeds, epoch variation, replacement semantics, distributed shard conservation, length-bucket alignment, and token-budget limits.


- The standalone sampling artifact must remain Java-only and must not depend on Aljabr, autograd, `Dataset`, or `DataLoader`. New tensor-independent samplers belong there; dataset-aware adapters and tensor-specific sampling facades stay in `tafkir-learn-data` until the generic dataset contract is extracted.


- Before changing or removing the legacy NN or optimizer artifacts, consult [docs/architecture/NN_OPTIMIZER_CONSUMER_MIGRATION_AUDIT.md](docs/architecture/NN_OPTIMIZER_CONSUMER_MIGRATION_AUDIT.md). It identifies confirmed direct Gradle consumers and migration order. Treat it as a partial inventory until source imports, tests, scripts, published POMs, and downstream repositories are scanned.
- `GradTensor` currently has no production declaration in the checked-in Tafkir tree or Aljabr `main`; its only Tafkir path is a test. Do not treat the `api` dependency edge as proof that this type exists. Before changing legacy NN signatures, capture the actual compile classpath/dependency origin; do not add a wrapper or migrate individual layers until the missing-type/source-integrity issue is resolved.


### Generic sampling module ownership

- The standalone Java-only module `:data:core:tafkir-learn-sampling` owns index/batch sampler contracts and algorithms, including class-balanced, stratified, and multi-label-balanced sampling over primitive label arrays.
- Preserve the public package `tech.kayys.tafkir.train.data` for compatibility. Do not reintroduce dependencies on `Dataset`, `DataLoader`, Aljabr, or autograd in this module.
- Keep dataset-aware factory overloads and tensor/data-loader integration in `:data:core:tafkir-learn-data`; it exports the sampling module with Gradle `api`.
- When adding sampling algorithms, add focused module-level tests for deterministic seeds, sample-count conservation, replacement behavior, index bounds, and label shape/validation. Statistical-quality claims require separate repeated-trial tests.
