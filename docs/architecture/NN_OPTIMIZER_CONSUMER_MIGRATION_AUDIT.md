# NN and Optimizer Consumer Migration Audit

Status: Source/build-file inventory; migration not yet complete  
Base: `main` at the time this audit branch was created  
Scope: Tafkir's legacy `tafkir-learn-nn` and `tafkir-learn-optim` surfaces

## Findings

The duplicate foundation is larger than one NN module and one optimizer artifact.

### Legacy neural API

The `:models:nn-core:tafkir-learn-nn` project is exposed through several historical Gradle aliases, notably `:ml:tafkir-ml-nn` and `:training:tafkir-learn-nn`. The module itself declares `:ml:tafkir-ml-autograd` as an API dependency because its public model/parameter signatures expose `GradTensor`. However, a complete recursive Git tree inspection of the current Tafkir `main` branch found no production `GradTensor.java` (or other production declaration); the only path containing that type name is `GradTensorAutogradTest.java`. The autograd module's checked-in production sources include `TafkirAutograd` and other helpers, but no `GradTensor` implementation. A recursive inspection of Aljabr `main` likewise found no `GradTensor` declaration; its canonical public type is `tech.kayys.aljabr.core.tensor.Tensor`. Therefore the `api` dependency correction makes the declared dependency visible but does not establish a valid source for the referenced type.

Direct Gradle consumers confirmed by their checked-in build files:

| Consumer project | Declared dependency | Why it matters |
|---|---|---|
| `:models:nn-audio:tafkir-nn-audio` | `:ml:tafkir-ml-nn`, `:ml:tafkir-ml-autograd` | Audio model/layer code compiles against legacy NN/autograd |
| `:models:nn-multimodal:tafkir-nn-multimodal` | `:ml:tafkir-ml-nn`, `:ml:tafkir-ml-autograd` | Multimodal model/layer code compiles against legacy NN/autograd |
| `:models:nn-rnn:tafkir-nn-rnn` | `:ml:tafkir-ml-nn`, `:ml:tafkir-ml-autograd` | Recurrent model/layer code compiles against legacy NN/autograd |
| `:models:nn-vision:tafkir-nn-cnn` | `:ml:tafkir-ml-nn`, `:ml:tafkir-ml-autograd` | CNN model/layer code compiles against legacy NN/autograd |
| `:models:nn-vision:tafkir-nn-vision` | `:ml:tafkir-ml-nn`, `:ml:tafkir-ml-cnn`, `:ml:tafkir-ml-autograd` | Vision code compiles against the legacy NN stack |
| `:nlp:core:tafkir-nlp` | `:ml:tafkir-ml-nn`, `:ml:tafkir-ml-autograd` | NLP model code compiles against legacy NN/autograd |
| `:training:loop:tafkir-learn-trainer` | `:ml:tafkir-ml-nn`, `:ml:tafkir-ml-autograd` (both API) | Canonical legacy trainer exports the NN/autograd API transitively |
| `:ecosystem:examples:tafkir-train-examples` | `:ml:tafkir-ml-nn`, `:ml:tafkir-ml-autograd` | Public examples are still taught against the old stack |
| `:training:optim:tafkir-learn-optim` | `:ml:tafkir-ml-nn`, `:ml:tafkir-ml-autograd` | Legacy optimizer algorithms are coupled to legacy parameters |

The source tree also contains a separate `:models:nn-core:tafkir-nn` project and legacy aliases pointing to the same physical `tafkir-learn-nn` directory. The settings file must be treated as a compatibility map, not evidence that these are independent implementations.

### Optimizer duplication

The `:models:nn-core:tafkir-learn-nn` source tree contains an `optimize` package with Adam, AdamW, Adadelta, Adagrad, Lion, NAdam, RAdam, RMSprop, and SGD implementations, plus gradient scaling/clipping and SAM/Lookahead helpers.

The separate `:training:optim:tafkir-learn-optim` artifact contains another set of training optimizer-adjacent classes, but also schedulers, quantization, pruning, graph fusion, gradient checkpointing, and distillation. Its current direct Gradle consumers include:

| Consumer project | Declared dependency | Migration note |
|---|---|---|
| `:training:loop:tafkir-learn-trainer` | `:ml:tafkir-ml-optimize` (API) | Trainer currently exports the old optimizer artifact through a legacy alias |
| `:ecosystem:examples:tafkir-train-examples` | `:ml:tafkir-ml-optimize` | Examples need migration before old algorithms can be retired |

The alias `:ml:tafkir-ml-optimize` maps to `:training:optim:tafkir-learn-optim`. Confirm all references in source, tests, scripts, published POMs, and downstream repositories before removing it.

### Aljabr replacement surface

Aljabr already exposes:
- `tech.kayys.aljabr.core.nn.NNModule`, `Parameter`, and `Linear` using `Tensor`.
- Module composition, parameter traversal, train/eval mode, device movement, and state ownership.
- `tech.kayys.aljabr.optim.Optimizer` and tensor-based optimizer implementations, including AdamW, SGD, Adagrad, Adadelta, Lion, Nadam, RAdam, and RMSProp.

The Aljabr optimizer SPI accepts named `Parameter` and `Tensor` gradient maps. Its semantics are not source-compatible with Tafkir's legacy `Optimizer.step()` and raw-float-array mutation model. A migration adapter must not conceal this difference or duplicate optimizer state ownership.

## Reproducing the type-resolution diagnosis

The checked-in build configuration provides these facts:

- `settings.gradle.kts` includes a sibling Aljabr checkout as a composite build when found.
- The Tafkir CI workflow checks out Aljabr into a sibling `aljabr/` directory before building Tafkir, so that composite-build path is active in that workflow.
- `:runtime:autograd:tafkir-ml-autograd` declares `tech.kayys.aljabr:aljabr-tensor:0.1.0-SNAPSHOT` as an API dependency.
- `:models:nn-core:tafkir-learn-nn` exposes the autograd module as an API dependency, but neither module contains a production `GradTensor` declaration in the inspected source trees.

The next CI diagnosis must capture the resolved classpath rather than infer it from declarations. From the Tafkir checkout, run:

```bash
./gradlew :models:nn-core:tafkir-learn-nn:dependencies --configuration compileClasspath
./gradlew :models:nn-core:tafkir-learn-nn:compileJava --info
```

If `compileJava` succeeds, inspect every resolved compile-classpath JAR for `tech/kayys/tafkir/ml/autograd/GradTensor.class` and record the owning artifact and version. If it fails with unresolved `GradTensor`, preserve that compiler output as the source-integrity failure. Do not infer that the sibling composite build supplied the missing Tafkir package: composite inclusion only explains Aljabr project substitution, not a Tafkir class absent from both source trees.

## Migration order

1. **Resolve the type/source integrity issue first.** The checked-in Tafkir production tree has no `GradTensor` declaration, and neither does Aljabr `main`; only a Tafkir test file references its implementation. The latest Tafkir CI run for the dependency visibility correction is still queued, so its compile result is not yet known. If CI resolves the type, identify the exact artifact and version from the resolved compile classpath before relying on it; treat a stale local or published artifact as compatibility debt, not as the canonical source. If CI fails, the legacy NN/autograd surface is not buildable from the checked-in sources as declared. Do not add a speculative wrapper or continue a leaf-layer migration until this is settled.
2. **Choose one model API.** Migrate a small leaf layer and a single representative consumer to Aljabr `Tensor`/`core.nn`; add a compile fixture and forward/gradient parity tests.
3. **Migrate model families incrementally.** Audio, multimodal, RNN, CNN, vision, NLP, trainer, and examples are explicit consumers and must be handled before retiring the old NN artifact.
4. **Choose one optimizer API.** Migrate the trainer's optimizer integration to Aljabr's named-parameter/gradient contract, including state serialization, gradient clearing, clipping/scaling, and scheduler sequencing.
5. **Reclassify remaining training helpers.** Keep Tafkir-owned schedulers, QAT, pruning, checkpointing, and distillation workflows. Move only reusable tensor algorithms to Aljabr through Aljabr changes; do not preserve a catch-all optimizer artifact merely for package compatibility.
6. **Remove aliases and duplicate source only after all internal and downstream consumers compile.** Published artifacts and external users require a deliberate compatibility window.

## Validation still required

- This audit is based on repository tree and selected Gradle build-file inspection; it is not a complete source import/reference scan or downstream repository scan.
- No Gradle build or tests were run during this audit.
- CI must verify the actual origin of `GradTensor` (if it resolves at all) and build all direct consumer projects before any destructive migration. Capture `dependencyInsight`/compile classpath evidence for `:models:nn-core:tafkir-learn-nn`; a dependency declaration alone is insufficient.
- Add independent compile fixtures for the Aljabr NN and optimizer contracts before removing legacy APIs.


## First Aljabr migration seam: model contract, not an individual layer

A follow-up source inspection of both current main branches confirms that a leaf-only Linear replacement is not a safe first code change.

Tafkir's current NNModule declares `public abstract GradTensor forward(GradTensor input);`. Its Parameter, stateDict, Safetensors/GGUF methods, and legacy optimizer-facing APIs also expose or store GradTensor. Its current Linear therefore cannot be replaced with Aljabr's Linear without changing the superclass and all affected signatures.

Aljabr's actual implementation lives in `:plugins:ml:aljabr-nn` (not in the tensor/core artifact). Its model contract is `NNModule.forward(Tensor)`; it owns parameter/buffer tensors, supports explicit ComputeBackend selection, and has lifecycle-managed tensor ownership. Aljabr's Parameter is a handle around a live Tensor and delegates replacement to its owning module. Aljabr's Linear accepts long feature dimensions and can be constructed with an explicit backend. These semantics are materially different from Tafkir's legacy GradTensor parameter wrapper and float-array mutation optimizers.

**Migration consequence:** the first implementation must establish a parallel, Aljabr-native trainer/model path in Tafkir's optional Aljabr integration, or deliberately migrate the canonical trainer/model contracts together. It must not subclass or wrap the legacy Tafkir NNModule and pretend the two tensor types are interchangeable. The existing generic distillation contracts already permit backend-specific tensor types; they should remain backend-neutral.

### Verified Aljabr API ownership and dependencies

- `:plugins:ml:aljabr-nn` exposes the NN module and parameter abstractions and depends on `:plugins:ml:aljabr-tensor`.
- `:plugins:ml:aljabr-tensor` exposes Tensor; the CPU backend is test-scoped in the NN module, so production consumers must select/provide their backend.
- `:plugins:ml:aljabr-optim` consumes Aljabr Parameter and named Tensor gradient maps. Its optimizer updates parameters through Parameter.updateTensor and manages tensor-valued optimizer state.
- A Tafkir integration that uses these APIs must declare the NN and optimizer artifacts explicitly; depending only on aljabr-tensor is insufficient for model/optimizer integration.

### Current CI evidence and the unresolved type

The old rerun `50725913443` targets commit `bc19a76e8e49fb4c15f31c5c67b864a292091f74`, so it is not evidence for the current main head. The current main head at this follow-up is `574933fcd0c3e94bf4ad4f28d1b32af188dd58b5`; its Tafkir CI run is `50993304766` and is queued. Do not treat either queued run as a successful build.

The repository tree still contains GradTensorAutogradTest.java but no production declaration of GradTensor. The test's reference to that type is not evidence of a working implementation. The resolved JDK 25 CI compile classpath remains the required source of truth. If the current CI build fails, first repair the missing legacy source or remove/migrate the stale legacy surface as a coherent change; do not add a shim based on Aljabr Tensor without proving equivalent autograd and ownership semantics.
