package tech.kayys.tafkir.train.data;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import org.junit.jupiter.api.Test;

class GenericSamplerContractsTest {

    @Test
    void randomSamplerIsDeterministicAndHonorsReplacement() {
        RandomSampler first = new RandomSampler(17L);
        RandomSampler second = new RandomSampler(17L);

        List<Integer> firstDraw = first.sample(64);
        assertEquals(firstDraw, second.sample(64));
        assertEquals(64, firstDraw.size());
        assertEquals(64, new HashSet<>(firstDraw).size());

        RandomSampler withReplacement = new RandomSampler(128, true, 17L);
        List<Integer> replacementDraw = withReplacement.sample(8);
        assertEquals(replacementDraw, new RandomSampler(128, true, 17L).sample(8));
        assertEquals(128, replacementDraw.size());
        assertTrue(replacementDraw.stream().allMatch(index -> index >= 0 && index < 8));
        assertThrows(IllegalArgumentException.class, () -> new RandomSampler(9, false, 1L).sample(8));
    }

    @Test
    void distributedSamplerPartitionsAndPadsOrDropsToEqualShardSizes() {
        int datasetSize = 11;
        List<Integer> padded = new ArrayList<>();
        for (int rank = 0; rank < 3; rank++) {
            List<Integer> shard = new DistributedSampler(3, rank, false, false, 5L).sample(datasetSize);
            assertEquals(4, shard.size());
            padded.addAll(shard);
        }
        assertEquals(12, padded.size());
        assertEquals(Set.of(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10), new HashSet<>(padded));

        List<Integer> dropped = new ArrayList<>();
        for (int rank = 0; rank < 3; rank++) {
            List<Integer> shard = new DistributedSampler(3, rank, false, true, 5L).sample(datasetSize);
            assertEquals(3, shard.size());
            dropped.addAll(shard);
        }
        assertEquals(9, dropped.size());
        assertEquals(9, new HashSet<>(dropped).size());
    }

    @Test
    void distributedSamplerChangesDeterministicallyAcrossEpochs() {
        DistributedSampler base = new DistributedSampler(2, 0, true, false, 91L);
        List<Integer> epochThree = base.forEpoch(3L).sample(64);
        assertEquals(epochThree, base.forEpoch(3L).sample(64));
        assertNotEquals(epochThree, base.forEpoch(4L).sample(64));
    }

    @Test
    void lengthBucketSamplerPreservesIndicesAndBatchAlignment() {
        int[] lengths = {9, 2, 7, 1, 8, 3, 6, 4, 5, 10, 11};
        LengthBucketBatchSampler sampler = new LengthBucketBatchSampler(
                lengths, 4, 2, true, false, false, 23L);

        List<Integer> indices = sampler.sample(lengths.length);
        assertEquals(lengths.length, indices.size());
        assertEquals(lengths.length, new HashSet<>(indices).size());
        assertEquals(lengths.length, sampler.sampleCount(lengths.length));
        assertThrows(IllegalArgumentException.class, () -> sampler.sample(lengths.length - 1));

        LengthBucketBatchSampler dropLast = new LengthBucketBatchSampler(lengths, 4, true, 23L);
        assertEquals(8, dropLast.sample(lengths.length).size());
        assertEquals(8, dropLast.sampleCount(lengths.length));
    }

    @Test
    void tokenBudgetSamplerRespectsBudgetsAndConservesIndices() {
        int[] lengths = {2, 3, 4, 5, 6, 7, 8, 20};
        TokenBudgetBatchSampler sampler = new TokenBudgetBatchSampler(
                lengths, 16, 4, false, false, 31L);

        List<List<Integer>> batches = sampler.sampleBatches(lengths.length);
        List<Integer> allIndices = batches.stream().flatMap(List::stream).toList();
        assertEquals(lengths.length, allIndices.size());
        assertEquals(lengths.length, new HashSet<>(allIndices).size());

        for (List<Integer> batch : batches) {
            int maxLength = batch.stream().mapToInt(index -> lengths[index]).max().orElse(0);
            if (batch.size() > 1) {
                assertTrue((long) maxLength * batch.size() <= 16L);
            }
            assertTrue(batch.size() <= 4);
        }
        assertEquals(batches.size(), sampler.batchCount(lengths.length));
    }

    @Test
    void tokenBudgetSamplerRejectsMismatchedDatasetSize() {
        TokenBudgetBatchSampler sampler = new TokenBudgetBatchSampler(new int[] {2, 4, 6}, 12, 7L);
        assertThrows(IllegalArgumentException.class, () -> sampler.sampleBatches(2));
    }
}
