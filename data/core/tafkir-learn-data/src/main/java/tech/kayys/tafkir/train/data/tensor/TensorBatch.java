package tech.kayys.tafkir.train.data.tensor;

import java.util.Objects;
import tech.kayys.tafkir.ml.autograd.GradTensor;
import tech.kayys.tafkir.train.data.DataLoader;

/**
 * A tensor-backed supervised mini-batch.
 *
 * <p>This is the tensor-package counterpart of the legacy
 * {@link DataLoader.Batch} type. Use it in new tensor-specific APIs while
 * existing DataLoader methods retain their compatibility return types.</p>
 */
public record TensorBatch(GradTensor inputs, GradTensor labels) {
    public TensorBatch {
        Objects.requireNonNull(inputs, "inputs must not be null");
        Objects.requireNonNull(labels, "labels must not be null");
        // Reuse the established validation contract.
        new DataLoader.Batch(inputs, labels);
    }

    public static TensorBatch from(DataLoader.Batch batch) {
        Objects.requireNonNull(batch, "batch must not be null");
        return new TensorBatch(batch.inputs(), batch.labels());
    }

    public DataLoader.Batch toLegacyBatch() {
        return new DataLoader.Batch(inputs, labels);
    }
}
