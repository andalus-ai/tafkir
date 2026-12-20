package tech.kayys.tafkir.train.data.tensor;

import java.util.List;
import java.util.Objects;
import java.util.function.Function;
import tech.kayys.tafkir.ml.autograd.GradTensor;

/**
 * Tensor-specific sample collation kept behind the tensor data boundary.
 *
 * <p>The legacy {@code DataLoader} collators remain available for source
 * compatibility. New tensor-package APIs use these routines directly and
 * materialize the tensor-package batch contracts without round-tripping
 * through legacy nested result records.</p>
 */
final class TensorCollation {
    private TensorCollation() {
    }

    static TensorBatch collate(List<TensorSample> samples) {
        requireBatch(samples);
        GradTensor[] inputs = new GradTensor[samples.size()];
        GradTensor[] labels = new GradTensor[samples.size()];
        for (int index = 0; index < samples.size(); index++) {
            TensorSample sample = Objects.requireNonNull(samples.get(index), "batch sample must not be null");
            inputs[index] = Objects.requireNonNull(sample.input(), "sample input tensor must not be null");
            labels[index] = Objects.requireNonNull(sample.label(), "sample label tensor must not be null");
        }
        return new TensorBatch(stack("inputs", inputs), stack("labels", labels));
    }

    static PaddedTensorBatch collatePadded(
            List<TensorSample> samples,
            float inputPadValue,
            float labelPadValue) {
        requireBatch(samples);
        GradTensor[] inputs = new GradTensor[samples.size()];
        GradTensor[] labels = new GradTensor[samples.size()];
        for (int index = 0; index < samples.size(); index++) {
            TensorSample sample = Objects.requireNonNull(samples.get(index), "batch sample must not be null");
            inputs[index] = Objects.requireNonNull(sample.input(), "sample input tensor must not be null");
            labels[index] = Objects.requireNonNull(sample.label(), "sample label tensor must not be null");
        }
        PaddedValues paddedInputs = pad("inputs", inputs, inputPadValue);
        PaddedValues paddedLabels = pad("labels", labels, labelPadValue);
        return new PaddedTensorBatch(
                paddedInputs.values(),
                paddedLabels.values(),
                paddedInputs.mask(),
                paddedLabels.mask(),
                paddedInputs.lengths(),
                paddedLabels.lengths());
    }

    private static GradTensor stack(String name, GradTensor[] tensors) {
        if (tensors.length == 0) {
            throw new IllegalArgumentException(name + " batch must not be empty");
        }
        return GradTensor.stack(0, tensors);
    }

    private static PaddedValues pad(String name, GradTensor[] tensors, float padValue) {
        if (tensors.length == 0) {
            throw new IllegalArgumentException(name + " batch must not be empty");
        }
        long[] baseShape = tensors[0].shape();
        if (baseShape.length == 0) {
            throw new IllegalArgumentException(name + " tensors must have rank >= 1 for padding");
        }
        int trailingSize = trailingSize(baseShape, name);
        int[] lengths = new int[tensors.length];
        int maxLength = 0;
        for (int index = 0; index < tensors.length; index++) {
            GradTensor tensor = Objects.requireNonNull(tensors[index], name + " tensor must not be null");
            long[] shape = tensor.shape();
            if (shape.length != baseShape.length) {
                throw new IllegalArgumentException(name + " tensors must have same rank");
            }
            for (int dimension = 1; dimension < shape.length; dimension++) {
                if (shape[dimension] != baseShape[dimension]) {
                    throw new IllegalArgumentException(name + " tensors must match on trailing dimensions");
                }
            }
            lengths[index] = Math.toIntExact(shape[0]);
            maxLength = Math.max(maxLength, lengths[index]);
        }

        long[] paddedShape = new long[baseShape.length + 1];
        paddedShape[0] = tensors.length;
        paddedShape[1] = maxLength;
        System.arraycopy(baseShape, 1, paddedShape, 2, baseShape.length - 1);
        int paddedSize = Math.toIntExact(elementCount(paddedShape));
        float[] values = new float[paddedSize];
        if (padValue != 0.0f) {
            java.util.Arrays.fill(values, padValue);
        }
        float[] mask = new float[Math.multiplyExact(tensors.length, maxLength)];
        for (int row = 0; row < tensors.length; row++) {
            float[] source = tensors[row].data();
            for (int position = 0; position < lengths[row]; position++) {
                int sourceOffset = Math.multiplyExact(position, trailingSize);
                int targetOffset = Math.multiplyExact(Math.addExact(Math.multiplyExact(row, maxLength), position), trailingSize);
                System.arraycopy(source, sourceOffset, values, targetOffset, trailingSize);
                mask[row * maxLength + position] = 1.0f;
            }
        }
        return new PaddedValues(
                GradTensor.of(values, paddedShape),
                GradTensor.of(mask, tensors.length, maxLength),
                lengths);
    }

    private static int trailingSize(long[] shape, String name) {
        long size = 1L;
        for (int dimension = 1; dimension < shape.length; dimension++) {
            size = Math.multiplyExact(size, shape[dimension]);
        }
        try {
            return Math.toIntExact(size);
        } catch (ArithmeticException exception) {
            throw new IllegalArgumentException(name + " trailing dimensions are too large", exception);
        }
    }

    private static long elementCount(long[] shape) {
        long size = 1L;
        for (long dimension : shape) {
            size = Math.multiplyExact(size, dimension);
        }
        return size;
    }

    private static void requireBatch(List<?> samples) {
        Objects.requireNonNull(samples, "batch must not be null");
        if (samples.isEmpty()) {
            throw new IllegalArgumentException("batch must not be empty");
        }
    }

    private record PaddedValues(GradTensor values, GradTensor mask, int[] lengths) {
    }
}
