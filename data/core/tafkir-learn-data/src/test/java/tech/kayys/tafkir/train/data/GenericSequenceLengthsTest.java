package tech.kayys.tafkir.train.data;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;
import org.junit.jupiter.api.Test;

class GenericSequenceLengthsTest {
    @Test
    void extractsLengthsFromGenericRows() {
        Dataset<String> dataset = datasetOf(List.of("a", "abcd", "xy"));

        assertArrayEquals(
                new int[] {1, 4, 2},
                GenericSequenceLengths.lengths(dataset, String::length));
    }

    @Test
    void rejectsNullInputsAndNegativeLengths() {
        Dataset<String> dataset = datasetOf(List.of("one"));

        assertThrows(NullPointerException.class,
                () -> GenericSequenceLengths.lengths(null, String::length));
        assertThrows(NullPointerException.class,
                () -> GenericSequenceLengths.lengths(dataset, null));
        assertThrows(IllegalArgumentException.class,
                () -> GenericSequenceLengths.lengths(dataset, ignored -> -1));
    }

    @Test
    void supportsEmptyDatasets() {
        Dataset<String> dataset = datasetOf(List.of());

        assertArrayEquals(new int[0], GenericSequenceLengths.lengths(dataset, String::length));
    }

    private static <T> Dataset<T> datasetOf(List<T> values) {
        return new Dataset<>() {
            @Override
            public T get(int index) {
                return values.get(index);
            }

            @Override
            public int size() {
                return values.size();
            }
        };
    }
}
