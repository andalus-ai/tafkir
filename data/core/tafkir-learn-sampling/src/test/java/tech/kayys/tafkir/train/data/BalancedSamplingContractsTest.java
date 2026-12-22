package tech.kayys.tafkir.train.data;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.HashSet;
import org.junit.jupiter.api.Test;

class BalancedSamplingContractsTest {

    @Test
    void classBalancedSamplerPreservesBatchCountAndReplacementRules() {
        int[] labels = {0, 0, 0, 1, 1, 2};
        ClassBalancedBatchSampler sampler = new ClassBalancedBatchSampler(labels, 3, 4, true, 17L);
        var indices = sampler.sample(labels.length);
        assertEquals(12, indices.size());
        assertEquals(indices, new ClassBalancedBatchSampler(labels, 3, 4, true, 17L).sample(labels.length));
        assertThrows(IllegalArgumentException.class,
                () -> new ClassBalancedBatchSampler(labels, 4, 2, false, 17L));
    }

    @Test
    void stratifiedSamplerCoversRequestedExamplesWithoutReplacement() {
        int[] labels = {0, 0, 0, 0, 1, 1, 2, 2};
        StratifiedBatchSampler sampler = new StratifiedBatchSampler(labels, 2, 4, false, 23L);
        var indices = sampler.sample(labels.length);
        assertEquals(8, indices.size());
        assertEquals(8, new HashSet<>(indices).size());
        assertEquals(8, sampler.sampleCount(labels.length));
    }

    @Test
    void multiLabelSamplerAcceptsPrimitiveMatrixFormsAndChecksDatasetSize() {
        boolean[][] labels = {{true, false}, {false, true}, {true, true}, {false, false}};
        MultiLabelBalancedBatchSampler sampler = new MultiLabelBalancedBatchSampler(labels, 2, 3, true, 31L);
        assertEquals(6, sampler.sample(labels.length).size());
        assertEquals(2, sampler.columns());
        assertThrows(IllegalArgumentException.class, () -> sampler.sample(labels.length - 1));
    }
}
