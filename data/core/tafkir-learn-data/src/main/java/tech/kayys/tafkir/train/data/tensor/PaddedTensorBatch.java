package tech.kayys.tafkir.train.data.tensor;

import java.util.Objects;
import tech.kayys.tafkir.ml.autograd.GradTensor;
import tech.kayys.tafkir.train.data.DataLoader;
import tech.kayys.tafkir.train.data.internal.DataLoaderTensorBatchValidationRules;

/**
 * A padded tensor mini-batch with masks and original sequence lengths.
 *
 * <p>This tensor-package contract validates itself through the shared tensor
 * validation rules. The legacy nested type is used only by explicit conversion
 * methods, not as an implementation dependency for construction.</p>
 */
public record PaddedTensorBatch(
        GradTensor inputs,
        GradTensor labels,
        GradTensor inputMask,
        GradTensor labelMask,
        int[] inputLengths,
        int[] labelLengths) {

    public PaddedTensorBatch {
        inputs = DataLoaderTensorBatchValidationRules.requireTensor("inputs", inputs);
        labels = DataLoaderTensorBatchValidationRules.requireTensor("labels", labels);
        inputMask = DataLoaderTensorBatchValidationRules.requireTensor("inputMask", inputMask);
        labelMask = DataLoaderTensorBatchValidationRules.requireTensor("labelMask", labelMask);
        inputLengths = DataLoaderTensorBatchValidationRules.copyLengths("inputLengths", inputLengths);
        labelLengths = DataLoaderTensorBatchValidationRules.copyLengths("labelLengths", labelLengths);
        DataLoaderTensorBatchValidationRules.validatePadded("inputs", inputs, inputMask, inputLengths);
        DataLoaderTensorBatchValidationRules.validatePadded("labels", labels, labelMask, labelLengths);
        DataLoaderTensorBatchValidationRules.requireCompatibleBatchDimensions(inputs, labels);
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
