package tech.kayys.tafkir.train.data.tensor;

import tech.kayys.tafkir.train.data.DataLoader;
import tech.kayys.tafkir.train.data.PaddingEfficiencyReport;

import java.util.Objects;

/**
 * Tensor-training diagnostics for label distributions, distribution drift,
 * and padding efficiency.
 *
 * <p>All calculations remain in the canonical diagnostics implementation;
 * this class is a focused API entry point, not a second implementation.</p>
 */
public final class TensorDataDiagnostics {
    private TensorDataDiagnostics() {
    }

    public static DataLoader.ClassificationDistributionReport classification(
            DataLoader.TensorDataLoader loader, int numClasses) {
        return DataLoader.classificationDistribution(Objects.requireNonNull(loader, "loader"), numClasses);
    }

    public static DataLoader.ClassificationDistributionReport classification(
            DataLoader.TensorDataLoader loader) {
        return DataLoader.classificationDistribution(Objects.requireNonNull(loader, "loader"));
    }

    public static DataLoader.ClassificationDistributionReport classification(
            Iterable<DataLoader.Batch> batches, int numClasses) {
        return DataLoader.classificationDistribution(Objects.requireNonNull(batches, "batches"), numClasses);
    }

    public static DataLoader.ClassificationDistributionReport classification(
            Iterable<DataLoader.Batch> batches) {
        return DataLoader.classificationDistribution(Objects.requireNonNull(batches, "batches"));
    }

    public static DataLoader.ClassificationDistributionReport binary(
            DataLoader.TensorDataLoader loader) {
        return DataLoader.binaryDistribution(Objects.requireNonNull(loader, "loader"));
    }

    public static DataLoader.ClassificationDistributionReport binary(
            Iterable<DataLoader.Batch> batches) {
        return DataLoader.binaryDistribution(Objects.requireNonNull(batches, "batches"));
    }

    public static DataLoader.MultiLabelDistributionReport multiLabel(
            DataLoader.TensorDataLoader loader, int labelCount) {
        return DataLoader.multiLabelDistribution(Objects.requireNonNull(loader, "loader"), labelCount);
    }

    public static DataLoader.MultiLabelDistributionReport multiLabel(
            DataLoader.TensorDataLoader loader) {
        return DataLoader.multiLabelDistribution(Objects.requireNonNull(loader, "loader"));
    }

    public static DataLoader.MultiLabelDistributionReport multiLabel(
            Iterable<DataLoader.Batch> batches, int labelCount) {
        return DataLoader.multiLabelDistribution(Objects.requireNonNull(batches, "batches"), labelCount);
    }

    public static DataLoader.MultiLabelDistributionReport multiLabel(
            Iterable<DataLoader.Batch> batches) {
        return DataLoader.multiLabelDistribution(Objects.requireNonNull(batches, "batches"));
    }

    public static DataLoader.ClassificationDistributionDriftReport classificationDrift(
            DataLoader.ClassificationDistributionReport reference,
            DataLoader.ClassificationDistributionReport candidate) {
        return DataLoader.classificationDistributionDrift(reference, candidate);
    }

    public static DataLoader.MultiLabelDistributionDriftReport multiLabelDrift(
            DataLoader.MultiLabelDistributionReport reference,
            DataLoader.MultiLabelDistributionReport candidate) {
        return DataLoader.multiLabelDistributionDrift(reference, candidate);
    }

    public static PaddingEfficiencyReport paddingEfficiency(Iterable<DataLoader.PaddedBatch> batches) {
        return DataLoader.paddingEfficiency(Objects.requireNonNull(batches, "batches"));
    }
}
