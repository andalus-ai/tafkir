package tech.kayys.tafkir.train.data.tensor;

import org.junit.jupiter.api.Test;
import tech.kayys.tafkir.train.data.Dataset;
import tech.kayys.tafkir.train.data.LengthBucketBatchSampler;
import tech.kayys.tafkir.train.data.TokenBudgetBatchSampler;

import static org.junit.jupiter.api.Assertions.*;

class TensorSequenceSamplingTest {
    @Test
    void lengthBucketFacadeDelegatesAndPreservesEverySample() {
        int[] lengths = {9, 2, 7, 3, 5};
        LengthBucketBatchSampler sampler = TensorSequenceSampling.lengthBucket(
                lengths, 2, false, 17L);

        var indices = sampler.sample(lengths.length);

        assertEquals(lengths.length, indices.size());
        assertEquals(lengths.length, indices.stream().distinct().count());
        assertEquals(2, sampler.batchSize());
    }

    @Test
    void tokenBudgetFacadeRespectsTokenAndExampleBudgets() {
        int[] lengths = {2, 3, 4, 8, 1};
        TokenBudgetBatchSampler sampler = TensorSequenceSampling.tokenBudget(
                lengths, 8, 3, false, false, 23L);

        var batches = sampler.sampleBatches(lengths.length);

        assertEquals(lengths.length, batches.stream().mapToInt(java.util.List::size).sum());
        for (var batch : batches) {
            int maxLength = batch.stream().mapToInt(index -> lengths[index]).max().orElse(0);
            assertTrue(batch.size() <= 3);
            assertTrue((long) maxLength * batch.size() <= 8 || batch.size() == 1);
        }
    }

    @Test
    void datasetLengthExtractorOverloadUsesCanonicalDataset() {
        Dataset<Integer> dataset = Dataset.from(java.util.List.of(2, 5, 3, 7));
        var sampler = TensorSequenceSampling.lengthBucket(dataset, value -> value, 2, 5L);

        assertEquals(4, sampler.sample(dataset.size()).size());
    }

    @Test
    void invalidLengthsKeepCanonicalValidation() {
        assertThrows(IllegalArgumentException.class,
                () -> TensorSequenceSampling.lengthBucket(new int[]{1, -1}, 2, 1L));
        assertThrows(IllegalArgumentException.class,
                () -> TensorSequenceSampling.tokenBudget(new int[]{1}, 0, 1L));
    }
}
