package tech.kayys.tafkir.train.data;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;
import org.junit.jupiter.api.Test;

class DatasetAdaptersTest {

    @Test
    void legacyDatasetCanEnterCanonicalTrainingPipelineLazily() {
        tech.kayys.tafkir.ml.data.Dataset<String> legacy =
                tech.kayys.tafkir.ml.data.Dataset.of("a", "bb", "ccc");

        Dataset<String> canonical = DatasetAdapters.fromLegacy(legacy);

        assertEquals(3, canonical.size());
        assertEquals(List.of("a", "bb", "ccc"), canonical.toList());
        assertEquals(List.of(2, 3), canonical.map(String::length).drop(1).toList());
    }

    @Test
    void canonicalDatasetCanBeExposedThroughLegacyContract() {
        Dataset<Integer> canonical = Dataset.of(4, 5, 6);

        tech.kayys.tafkir.ml.data.Dataset<Integer> legacy =
                DatasetAdapters.toLegacy(canonical);

        assertEquals(3, legacy.size());
        assertEquals(List.of(4, 5, 6), legacy.toList());
    }
}
