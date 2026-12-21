package tech.kayys.tafkir.train.data;

final class SamplingInputRules {
    private SamplingInputRules() { }

    static int requireDatasetSize(int datasetSize) {
        if (datasetSize < 0) {
            throw new IllegalArgumentException("datasetSize must be non-negative, got: " + datasetSize);
        }
        return datasetSize;
    }
}
