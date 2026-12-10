package tech.kayys.tafkir.train.data;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

class GenericBatchingTest {
    @Test
    void fixedBatchesPreserveRemaindersUnlessDropped() {
        List<Integer> indices = List.of(0, 1, 2, 3, 4);

        assertEquals(
                List.of(List.of(0, 1), List.of(2, 3), List.of(4)),
                GenericBatching.fixedBatches(indices, 2, false));
        assertEquals(
                List.of(List.of(0, 1), List.of(2, 3)),
                GenericBatching.fixedBatches(indices, 2, true));
        assertThrows(NullPointerException.class, () -> GenericBatching.fixedBatches(null, 2, false));
    }

    @Test
    void batchCountValidatesCountsAndHonorsDropLast() {
        assertEquals(3, GenericBatching.batchCount(5, 2, false));
        assertEquals(2, GenericBatching.batchCount(5, 2, true));
        assertEquals(0, GenericBatching.batchCount(0, 2, false));
        assertThrows(IllegalArgumentException.class, () -> GenericBatching.batchCount(-1, 2, false));
        assertThrows(IllegalArgumentException.class, () -> GenericBatching.batchCount(5, 0, false));
    }

    @Test
    void epochIndicesAreDeterministicForSeededShuffle() {
        List<Integer> expectedEpoch0 = shuffledRange(8, 123L);
        long epoch1Seed = DataLoaderShuffleSeeds.forEpoch(123L, true, 1L);
        List<Integer> expectedEpoch1 = shuffledRange(8, epoch1Seed);

        assertEquals(expectedEpoch0, GenericBatching.epochIndices(8, null, true, 123L, true, 0L));
        assertEquals(expectedEpoch1, GenericBatching.epochIndices(8, null, true, 123L, true, 1L));
        assertNotEquals(expectedEpoch0, expectedEpoch1);
        assertThrows(IllegalArgumentException.class,
                () -> GenericBatching.epochIndices(-1, null, false, null, false, 0L));
    }

    @Test
    void samplerOrderBypassesShuffle() {
        IndexSampler sampler = new IndexSampler() {
            @Override
            public List<Integer> sample(int datasetSize) {
                return List.of(3, 1, 3);
            }

            @Override
            public int sampleCount(int datasetSize) {
                return 3;
            }
        };

        assertEquals(
                List.of(3, 1, 3),
                GenericBatching.epochIndices(5, sampler, true, 123L, true, 7L));
    }

    private static List<Integer> shuffledRange(int size, long seed) {
        List<Integer> indices = new ArrayList<>();
        for (int index = 0; index < size; index++) {
            indices.add(index);
        }
        Collections.shuffle(indices, new Random(seed));
        return indices;
    }
}
