package tech.kayys.tafkir.train.data;

import java.util.List;
import tech.kayys.tafkir.train.data.internal.DataLoaderBatchingRules;

/**
 * Generic index and fixed-size batch planning shared by non-tensor data loaders.
 *
 * <p>This class deliberately operates only on dataset sizes, samplers, and row
 * indices. Materializing domain values or tensor batches belongs to the
 * corresponding loader runtime.</p>
 */
final class GenericBatching {
    private GenericBatching() {
    }

    static List<Integer> epochIndices(
            int datasetSize,
            IndexSampler sampler,
            boolean shuffle,
            Long shuffleSeed,
            boolean reshuffleEachEpoch,
            long epoch) {
        return DataLoaderBatchingRules.epochIndices(
                datasetSize,
                sampler == null ? null : sampler::sample,
                shuffle,
                shuffleSeed,
                reshuffleEachEpoch,
                epoch);
    }

    static int batchCount(int sampleCount, int batchSize, boolean dropLast) {
        return DataLoaderBatchingRules.batchCount(sampleCount, batchSize, dropLast);
    }

    static List<List<Integer>> fixedBatches(List<Integer> indices, int batchSize, boolean dropLast) {
        return DataLoaderBatchingRules.fixedBatches(indices, batchSize, dropLast);
    }
}
