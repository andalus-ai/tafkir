package tech.kayys.tafkir.train.data.tensor;

import java.util.Objects;
import tech.kayys.tafkir.ml.autograd.GradTensor;
import tech.kayys.tafkir.train.data.DataLoader;
import tech.kayys.tafkir.train.data.internal.DataLoaderTensorBatchValidationRules;

/**
 * A tensor-backed supervised mini-batch.
 *
 * <p>This is the tensor-package counterpart of the legacy
 * {@link DataLoader.Batch} type. Its own validation is independent of the
 * legacy nested record; conversion methods remain compatibility bridges.</p>
 */
public record TensorBatch(GradTensor inputs, GradTensor labels) {
    public TensorBatch {
        inputs = DataLoaderTensorBatchValidationRules.requireTensor("inputs", inputs);
        labels = DataLoaderTensorBatchValidationRules.requireTensor("labels", labels);
        DataLoaderTensorBatchValidationRules.requireCompatibleBatchDimensions(inputs, labels);
    }

    /** Convert an existing legacy batch to the canonical tensor-package contract. */
    public static TensorBatch from(DataLoader.Batch batch) {
        Objects.requireNonNull(batch, "batch must not be null");
        return new TensorBatch(batch.inputs(), batch.labels());
    }

    /** Convert to the legacy nested result type for existing callers. */
    public DataLoader.Batch toLegacyBatch() {
        return new DataLoader.Batch(inputs, labels);
    }
}
