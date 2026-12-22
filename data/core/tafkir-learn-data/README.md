# Tafkir Training Data

This module currently contains the canonical training-data API under
`tech.kayys.tafkir.train.data` and a deprecated compatibility namespace under
`tech.kayys.tafkir.ml.data`.

## Ownership

Tafkir owns dataset composition, sampling, batching, splitting, preprocessing,
and training-data iteration. This artifact is currently transitional: generic
dataset operations coexist with Aljabr-backed tensor samples, collators, padded
batches, and tensor data loaders.

The presence of generic types in this artifact does **not** mean the artifact
is currently usable without the Aljabr/autograd dependency. That dependency
boundary is still being migrated.

## Canonical API

New code should use:

- `tech.kayys.tafkir.train.data.Dataset<T>`
- `tech.kayys.tafkir.train.data.DataLoader<T>`
- `tech.kayys.tafkir.train.data.IndexSampler` and related sampler contracts
- `tech.kayys.tafkir.train.data.multimodal` for multimodal training datasets
- `tech.kayys.tafkir.train.data.tensor` for tensor-backed sample and loader
  entry points where available

Do not add new features to `tech.kayys.tafkir.ml.data`. That namespace is
deprecated and retained only as a migration facade for existing callers.

## Current migration constraints

- `Dataset.Sample` is deprecated compatibility surface and still references
  `GradTensor`.
- `DataLoader` currently combines generic iteration with tensor-specific
  factories, collators, and batch types.
- Tensor-related implementation classes are not yet in a separately
  publishable optional artifact.
- The old `tafkir-data` module is a separate legacy utility module; its MNIST
  and image-augmentation APIs expose `TafkirTensor` and must migrate before
  that artifact can be retired.

Do not remove deprecated types or change dependency scopes until downstream
callers and tests have migrated. The target is a generic data API that compiles
without Aljabr plus an explicitly selected Aljabr tensor integration.

## Generic dataset workflow

```java
var dataset = Dataset.of("sample-a", "sample-b", "sample-c");
var split = dataset.split(0.8, 42L);
var loader = new DataLoader<>(split.train(), 2, true, false);

for (var batch : loader) {
    // Consume ordinary Java records without tensor-specific operations.
}
```
