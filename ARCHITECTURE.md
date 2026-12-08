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

### `models/` & `ml/` — Neural Layers & Architectures
* `models/nn-core/tafkir-nn`: Foundational neural building blocks (`Sequential`, `Linear`, `Conv2d`, `Dropout`, `LayerNorm`, `Attention`).
* `models/nn-vision/tafkir-nn-cnn`: Convolutional vision blocks and backbones.
* `models/nn-rnn/tafkir-nn-rnn`: Recurrent structures (LSTM, GRU, RNN).
* `models/nn-multimodal/tafkir-nn-multimodal`: Multi-modal projection and cross-attention blocks.
* `ml/core/tafkir-ml-core`: Scikit-learn style estimators, metrics, and cross-validation utilities.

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
