package tech.kayys.tafkir.train.data.tensor;

import java.util.Objects;
import tech.kayys.tafkir.ml.autograd.GradTensor;
import tech.kayys.tafkir.train.data.DataLoader;

/**
 * A padded tensor mini-batch with masks and original sequence lengths.
 *
 * <p>This additive tensor-package contract provides a migration target for
 * {@link DataLoader.PaddedBatch}; the existing nested type remains supported.</p>
 */
public record PaddedTensorBatch(
        GradTensor inputs,
        GradTensor labels,
        GradTensor inputMask,
        GradTensor labelMask,
        int[] inputLengths,
        int[] labelLengths) {

    public PaddedTensorBatch {
        DataLoader.PaddedBatch validated = new DataLoader.PaddedBatch(
                Objects.requireNonNull(inputs, "inputs must not be null"),
                Objects.requireNonNull(labels, "labels must not be null"),
                Objects.requireNonNull(inputMask, "inputMask must not be null"),
                Objects.requireNonNull(labelMask, "labelMask must not be null"),
                Objects.requireNonNull(inputLengths, "inputLengths must not be null"),
                Objects.requireNonNull(labelLengths, "labelLengths must not be null"));
        inputLengths = validated.inputLengths();
        labelLengths = validated.labelLengths();
    }

    public static PaddedTensorBatch from(DataLoader.PaddedBatch batch) {
        Objects.requireNonNull(batch, "batch must not be null");
        return new PaddedTensorBatch(
                batch.inputs(),
                batch.labels(),
                batch.inputMask(),
                batch.labelMask(),
                batch.inputLengths(),
                batch.labelLengths());
    }

    public DataLoader.PaddedBatch toLegacyBatch() {
        return new DataLoader.PaddedBatch(inputs, labels, inputMask, labelMask, inputLengths, labelLengths);
    }

    public TensorBatch batch() {
        return new TensorBatch(inputs, labels);
    }

    @Override
    public int[] inputLengths() {
        return inputLengths.clone();
    }

    @Override
    public int[] labelLengths() {
        return labelLengths.clone();
    }
}
