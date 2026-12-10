package tech.kayys.tafkir.train.data.tensor;

import java.util.List;
import java.util.Objects;
import tech.kayys.tafkir.ml.autograd.GradTensor;
import tech.kayys.tafkir.train.data.DataLoader;

/**
 * Tensor-backed dataset splitting and cross-validation entry points.
 *
 * <p>These methods delegate to the canonical split factories exposed through
 * DataLoader, preserving existing split semantics while moving new call sites
 * away from the mixed generic/tensor facade.</p>
 */
public final class TensorDatasetSplits {
    private TensorDatasetSplits() {
    }

    public static DataLoader.TensorDatasetSplit random(
            GradTensor inputs, GradTensor labels, double trainFraction, long seed) {
        return DataLoader.split(
                Objects.requireNonNull(inputs, "inputs must not be null"),
                Objects.requireNonNull(labels, "labels must not be null"),
                trainFraction,
                seed);
    }

    public static DataLoader.TensorDatasetThreeWaySplit random(
            GradTensor inputs,
            GradTensor labels,
            double trainFraction,
            double validationFraction,
            long seed) {
        return DataLoader.split(
                Objects.requireNonNull(inputs, "inputs must not be null"),
                Objects.requireNonNull(labels, "labels must not be null"),
                trainFraction,
                validationFraction,
                seed);
    }

    public static List<DataLoader.TensorDatasetFold> kFold(
            GradTensor inputs, GradTensor labels, int folds, long seed) {
        return DataLoader.kFold(
                Objects.requireNonNull(inputs, "inputs must not be null"),
                Objects.requireNonNull(labels, "labels must not be null"),
                folds,
                seed);
    }

    public static List<DataLoader.TensorDatasetFold> repeatedKFold(
            DataLoader.TensorDataset dataset, int folds, int repeats, long seed) {
        return DataLoader.repeatedKFold(
                Objects.requireNonNull(dataset, "dataset must not be null"),
                folds,
                repeats,
                seed);
    }

    public static List<DataLoader.TensorDatasetFold> groupKFold(
            DataLoader.TensorDataset dataset, int[] groups, int folds, long seed) {
        return DataLoader.groupKFold(
                Objects.requireNonNull(dataset, "dataset must not be null"),
                Objects.requireNonNull(groups, "groups must not be null"),
                folds,
                seed);
    }

    public static List<DataLoader.TensorDatasetFold> timeSeries(
            DataLoader.TensorDataset dataset, int splits) {
        return DataLoader.timeSeriesSplit(
                Objects.requireNonNull(dataset, "dataset must not be null"),
                splits);
    }
}
