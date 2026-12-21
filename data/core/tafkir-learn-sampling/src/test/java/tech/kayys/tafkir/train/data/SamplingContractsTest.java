package tech.kayys.tafkir.train.data;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.HashSet;
import org.junit.jupiter.api.Test;

class SamplingContractsTest {

    @Test
    void sequentialSamplerCoversDatasetInNaturalOrder() {
        SequentialSampler sampler = new SequentialSampler();
        assertEquals(java.util.List.of(0, 1, 2), sampler.sample(3));
        assertEquals(0, sampler.sampleCount(0));
        assertThrows(IllegalArgumentException.class, () -> sampler.sample(-1));
    }

    @Test
    void randomSamplerIsSeededAndHonorsReplacement() {
        RandomSampler first = new RandomSampler(12L);
        RandomSampler second = new RandomSampler(12L);
        assertEquals(first.sample(20), second.sample(20));
        assertEquals(20, new HashSet<>(first.sample(20)).size());

        RandomSampler replacement = new RandomSampler(40, true, 7L);
        assertEquals(40, replacement.sample(5).size());
        assertThrows(IllegalArgumentException.class, () -> replacement.sample(0));
    }

    @Test
    void subsetSamplerValidatesIndicesAgainstDatasetSize() {
        SubsetSampler sampler = new SubsetSampler(3, 1);
        assertEquals(java.util.List.of(3, 1), sampler.sample(4));
        assertThrows(IllegalArgumentException.class, () -> sampler.sample(3));
    }
}
