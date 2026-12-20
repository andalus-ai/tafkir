package tech.kayys.tafkir.train.data.tensor;

import java.util.List;
import java.util.Objects;
import java.util.function.Function;

import tech.kayys.tafkir.ml.autograd.GradTensor;
import tech.kayys.tafkir.train.data.DataLoader;

/**
 * Entry points for tensor-backed training data loading.
 *
 * <p>Generic dataset iteration remains in {@link DataLoader}. This facade
 * groups tensor-specific construction and collation APIs under the tensor
 * package while delegating to the existing implementations for compatibility
 * and a single source of behavior.</p>
 */
public final class TensorDataLoaders {
    private TensorDataLoaders() {}

    /**
     * Create a tensor loader builder for a dataset that yields one or more
     * tensors per sample.
     */
    public static DataLoader.TensorBuilder builder(DataLoader.TensorDatasetAdapter dataset) {
        return DataLoader.tensorBuilder(Objects.requireNonNull(dataset, "dataset must not be null"));
    }

    /** Create a basic paired-tensor loader. */
    public static DataLoader.TensorDataLoader from(
            GradTensor inputs,
            GradTensor labels,
            int batchSize) {
        return DataLoader.tensors(inputs, labels, batchSize);
    }

    /** Create a class-index classification loader. */
    public static DataLoader.TensorDataLoader classification(
            GradTensor inputs,
            int[] labels,
            int batchSize) {
        return DataLoader.classification(inputs, labels, batchSize);
    }

    /** Create a binary classification loader. */
    public static DataLoader.TensorDataLoader binary(
            GradTensor inputs,
            int[] labels,
            int batchSize) {
        return DataLoader.binary(inputs, labels, batchSize);
    }

    /** Collate dedicated tensor samples into a supervised batch. */
    public static Function<List<TensorSample>, DataLoader.Batch> batchCollate() {
        return DataLoader.tensorSampleBatchCollate();
    }

    /**
     * Collate dedicated tensor samples into the tensor-package batch contract.
     * The legacy DataLoader.Batch type remains available to existing callers.
     */
    public static Function<List<TensorSample>, TensorBatch> tensorBatchCollate() {
        return TensorCollation::collate;
    }

    /**
     * Collate variable-length tensor samples into a padded tensor-package batch.
     * Padding is applied along each sample's first dimension.
     */
    public static Function<List<TensorSample>, PaddedTensorBatch> tensorPaddedBatchCollate(
            float inputPadValue,
            float labelPadValue) {
        return samples -> TensorCollation.collatePadded(samples, inputPadValue, labelPadValue);
    }

    /** Collate legacy supervised samples into a padded tensor batch. */
    public static Function<List<tech.kayys.tafkir.train.data.Dataset.Sample>, PaddedTensorBatch>
            paddedBatchCollate(float inputPadValue, float labelPadValue) {
        return samples -> PaddedTensorBatch.from(
                DataLoader.paddedSampleBatchCollate(inputPadValue, labelPadValue).apply(samples));
    }
}
