package tech.kayys.tafkir.train.data;

import java.util.List;
import java.util.Objects;

final class TensorBatching {
    private TensorBatching() {
    }

    static List<Integer> epochIndices(
            DataLoader.TensorDatasetAdapter dataset,
            IndexSampler sampler,
            boolean shuffle,
            Long shuffleSeed) {
        return epochIndices(dataset, sampler, shuffle, shuffleSeed, false, 0L);
    }

    static List<Integer> epochIndices(
            DataLoader.TensorDatasetAdapter dataset,
            IndexSampler sampler,
            boolean shuffle,
            Long shuffleSeed,
            boolean reshuffleEachEpoch,
            long epoch) {
        Objects.requireNonNull(dataset, "dataset must not be null");
        return GenericBatching.epochIndices(
                dataset.size(), sampler, shuffle, shuffleSeed, reshuffleEachEpoch, epoch);
    }

    static List<Integer> epochIndices(
            int datasetSize,
            IndexSampler sampler,
            boolean shuffle,
            Long shuffleSeed,
            boolean reshuffleEachEpoch,
            long epoch) {
        return GenericBatching.epochIndices(
                datasetSize, sampler, shuffle, shuffleSeed, reshuffleEachEpoch, epoch);
    }

    static int batchCount(int sampleCount, int batchSize, boolean dropLast) {
        return GenericBatching.batchCount(sampleCount, batchSize, dropLast);
    }

    static List<List<Integer>> fixedBatches(List<Integer> indices, int batchSize, boolean dropLast) {
        return GenericBatching.fixedBatches(indices, batchSize, dropLast);
    }
}
