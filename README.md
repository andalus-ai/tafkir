# Tafkir

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![JDK 28 target](https://img.shields.io/badge/JDK-28%20target-orange.svg)](https://openjdk.org/)

A comprehensive machine learning, neural modeling, and deep learning training framework in pure Java, built on top of the **[Aljabr](https://github.com/andalus-ai/aljabr)** compute and ML foundation.

---

## 🏛️ Ecosystem Architecture

Tafkir is the **Training & Modeling framework** of the Wayang ML stack:

```
┌────────────────────────────────────────────────────────────────────────┐
│                          Wayang Platform                               │ ← Agent orchestration, MCP tools
├───────────────────────────────────┬────────────────────────────────────┤
│              Tafkir               │               AQLI               │
│   (Training & Model Development)  │    (Inference & Serving Runtime)   │
│  • Datasets & DataLoaders         │  • GGUF / ONNX / LiteRT Runners    │
│  • Training Loops & Lifecycle     │  • KV Cache & Continuous Batching  │
│  • Fine-tuning & Adaptation       │  • Model Distribution (HF/Panache) │
│  • Evaluation & Experiments      │  • Local SDK & Serving APIs        │
│  • Quantization-Aware Training    │  • Post-Training Quantization      │
├───────────────────────────────────┴────────────────────────────────────┤
│                       Aljabr Foundation                            │
│  • Tensor primitives (DefaultTensor, Shape, DType, Memory Layout)      │
│  • Hardware Backends (CPU Vector SIMD, Apple Metal, NVIDIA CUDA)      │
│  • Core compute, model and backend SPIs                                │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Key Capabilities

* **PyTorch-like Neural Modules**: `TafkirSequential`, `TafkirLinear`, `TafkirConv2d`, `TafkirReLU`, `TafkirMaxPool2d`, Attention, and Custom Layers.
* **Aljabr-backed Differentiation**: Tafkir composes Aljabr tensor, autograd, and optimizer foundations for training; it does not own a parallel differentiation engine.
* **Training Orchestration**: Training and validation loops, callbacks, lifecycle, scheduling, and experiment workflows. Numerical optimizer primitives are provided by Aljabr.
* **Loss Functions**: MSE, Cross-Entropy, Focal Loss, Triplet Loss, and custom losses.
* **Datasets & Transforms**: Out-of-the-box data loaders and preprocessors (MNIST, text tokenization, audio features).
* **Quantization & Compilers**: Quantization-aware training (QAT), TurboQuant, AWQ, and neural graph compilation.

---

## 💻 Example: Training an MLP

```java
// Define architecture
TafkirSequential model = new TafkirSequential(
    new TafkirLinear(784, 128),
    new TafkirReLU(),
    new TafkirLinear(128, 10)
);

// Configure trainer
TafkirTrainer trainer = new TafkirTrainer(
    model,
    new TafkirCrossEntropyLoss(),
    new TafkirAdam(model.parameters(), 0.001f),
    10 // epochs
);

// Train
trainer.fit(trainDataLoader, validationDataLoader);
```

---

## 📦 Project Structure

| Category | Modules | Description |
| :--- | :--- | :--- |
| **Data Pipelines** | `data/core/tafkir-data`<br>`data/core/tafkir-learn-data` | Datasets, data loaders, batching, and data transforms. |
| **Neural Layers** | `models/nn-core/tafkir-nn`<br>`models/nn-vision/tafkir-nn-cnn`<br>`models/nn-rnn/tafkir-nn-rnn`<br>`models/nn-multimodal/*` | Dense, convolutional, recurrent, and multimodal layers. |
| **Training Engine** | `training/api/tafkir-trainer-api`<br>`training/loop/tafkir-trainer`<br>`training/optim/tafkir-learn-optim` | Training loops, gradient accumulation, and optimizers. |
| **Aljabr integration** | `extensions/aljabr/*`<br>`runtime/autograd/tafkir-ml-autograd` | Integration with Aljabr computation foundations and compatibility facades. |
| **Quantization** | `inference/quantization/tafkir-quantizer-*` | AWQ, GPTQ, AutoRound, and TurboQuant algorithms. |
| **Tooling & CLI** | `ecosystem/cli/tafkir-cli`<br>`ecosystem/jupyter/tafkir-jupyter-kernel` | Training CLI and interactive Jupyter kernel integration. |

---

## 🛡️ Architectural Boundaries

To ensure clean architecture across the ecosystem:
1. **Foundation Dependency**: Tafkir consumes Aljabr foundation artifacts (`tech.kayys.aljabr:aljabr-tensor`, etc.) without maintaining duplicate backend implementations.
2. **Serving Separation**: Real-time production inference serving is owned by Aqli; Tafkir focuses on training, evaluation, and model synthesis.
3. **Automated Verification**: Run `./scripts/check-boundaries.sh` to enforce boundary rules in CI.

 
## Position in the Java AI/ML ecosystem

Tafkir is the training and adaptation component of the **AQLI + Aljabr + Tafkir** Java-first AI/ML ecosystem. JDK 28 is the strategic target; do not interpret this badge as a claim that every module and build plugin already supports JDK 28. The shared goal is practical capability coverage for workflows developers commonly assemble from PyTorch, Hugging Face Transformers, scikit-learn, training toolkits, and inference servers. This is a roadmap direction, not a claim of complete or drop-in parity.

- **Aljabr** supplies the independently usable ML/compute foundation: tensors, operators, model foundations, autograd/optimizer primitives, formats, and execution providers.
- **Tafkir** owns training, fine-tuning, adaptation, evaluation, dataset pipelines, and training lifecycle on top of Aljabr.
- **AQLI** owns inference, model lifecycle, deployment, scheduling, serving APIs, streaming, and production runtime.

Tafkir should be usable as embedded Java libraries and through Java APIs, CLI, JBang/scripts, and notebook/Jupyter workflows where supported. Training artifacts should be portable and handoff cleanly to Aljabr model APIs and AQLI deployment, without making AQLI a dependency of training.

See the [Triad Ecosystem Vision](https://github.com/andalus-ai/aqli/blob/main/docs/architecture/TRIAD_ECOSYSTEM_VISION.md) for the shared architecture, project boundaries, consumption modes, capability maturity rules, and acceptance criteria.


## Dataset API direction

New training code should use `tech.kayys.tafkir.train.data`. The historical `tech.kayys.tafkir.ml.data` namespace is deprecated for new development and remains available during migration. Use `DatasetAdapters.fromLegacy(...)` or `DatasetAdapters.toLegacy(...)` to bridge existing integrations without eagerly copying sample data. See [ARCHITECTURE.md](ARCHITECTURE.md) for the migration and compatibility policy.
