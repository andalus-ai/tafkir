package tech.kayys.tafkir.train.data;

import java.util.Objects;
import java.util.function.ToIntFunction;
import tech.kayys.tafkir.train.data.internal.DataLoaderCountRules;

/**
 * Extracts sequence lengths from generic dataset rows without loading tensor APIs.
 */
final class GenericSequenceLengths {
    private GenericSequenceLengths() {
    }

    static <T> int[] lengths(
            Dataset<? extends T> dataset,
            ToIntFunction<? super T> lengthExtractor) {
        Objects.requireNonNull(dataset, "dataset must not be null");
        Objects.requireNonNull(lengthExtractor, "lengthExtractor must not be null");
        int size = dataset.size();
        DataLoaderCountRules.requireDatasetSize(size);
        int[] lengths = new int[size];
        for (int index = 0; index < size; index++) {
            T sample = Objects.requireNonNull(dataset.get(index), "dataset sample must not be null");
            int length = lengthExtractor.applyAsInt(sample);
            if (length < 0) {
                throw new IllegalArgumentException("sequence lengths must be non-negative, got: " + length);
            }
            lengths[index] = length;
        }
        return lengths;
    }
}
