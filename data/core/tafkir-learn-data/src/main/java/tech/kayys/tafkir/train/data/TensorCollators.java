package tech.kayys.tafkir.train.data;

import java.util.List;
import java.util.Objects;
import java.util.function.Function;
import tech.kayys.tafkir.ml.autograd.GradTensor;
import tech.kayys.tafkir.train.data.tensor.TensorDataLoaders;
import tech.kayys.tafkir.train.data.tensor.TensorSample;

final class TensorCollators {
    private TensorCollators() {
    }

    static DataLoader.CollateFn defaultPairCollate() {
        return TensorCollators::collateFirstInputAndLabel;
    }

    static Function<List<Dataset.Sample>, DataLoader.Batch> sampleBatchCollate() {
        return batch -> TensorDataLoaders.tensorBatchCollate()
                .apply(batch.stream().map(TensorCollators::tensorSample).toList())
                .toLegacyBatch();
    }

    static Function<List<TensorSample>, DataLoader.Batch> tensorSampleBatchCollate() {
        return batch -> TensorDataLoaders.tensorBatchCollate().apply(batch).toLegacyBatch();
    }

    static Function<List<Dataset.Pair<GradTensor, GradTensor>>, DataLoader.Batch> tensorPairBatchCollate() {
        return batch -> TensorDataLoaders.tensorBatchCollate()
                .apply(batch.stream()
                        .map(pair -> new TensorSample(
                                Objects.requireNonNull(pair, "batch pair must not be null").left(),
                                pair.right()))
                        .toList())
                .toLegacyBatch();
    }

    static Function<List<Dataset.Sample>, DataLoader.PaddedBatch> paddedSampleBatchCollate(
            float inputPadValue,
            float labelPadValue) {
        return batch -> TensorDataLoaders.tensorPaddedBatchCollate(inputPadValue, labelPadValue)
                .apply(batch.stream().map(TensorCollators::tensorSample).toList())
                .toLegacyBatch();
    }

    static Function<List<Dataset.Pair<GradTensor, GradTensor>>, DataLoader.PaddedBatch> paddedTensorPairBatchCollate(
            float inputPadValue,
            float labelPadValue) {
        return batch -> TensorDataLoaders.tensorPaddedBatchCollate(inputPadValue, labelPadValue)
                .apply(batch.stream()
                        .map(pair -> new TensorSample(
                                Objects.requireNonNull(pair, "batch pair must not be null").left(),
                                pair.right()))
                        .toList())
                .toLegacyBatch();
    }

    private static TensorSample tensorSample(Dataset.Sample sample) {
        Objects.requireNonNull(sample, "batch sample must not be null");
        return new TensorSample(
                Objects.requireNonNull(sample.input(), "sample input tensor must not be null"),
                Objects.requireNonNull(sample.label(), "sample label tensor must not be null"));
    }

    private static DataLoader.Batch collateFirstInputAndLabel(
            List<Integer> indices,
            DataLoader.TensorDatasetAdapter dataset) {
        int numSamples = dataset.size(indices);
        int numTensors = dataset.get(0).length;
        if (numTensors < 2) {
            throw new IllegalStateException("TensorDataset must have at least 2 tensors (input and label)");
        }
        GradTensor[] inputs = new GradTensor[numSamples];
        GradTensor[] labels = new GradTensor[numSamples];
        for (int index = 0; index < numSamples; index++) {
            GradTensor[] sample = dataset.get(indices.get(index));
            inputs[index] = Objects.requireNonNull(sample[0], "input tensor must not be null");
            labels[index] = Objects.requireNonNull(sample[1], "label tensor must not be null");
        }
        return new DataLoader.Batch(GradTensor.stack(0, inputs), GradTensor.stack(0, labels));
    }
}
