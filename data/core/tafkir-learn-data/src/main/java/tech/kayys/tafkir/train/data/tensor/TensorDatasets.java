package tech.kayys.tafkir.train.data.tensor;

import java.util.Objects;
import tech.kayys.tafkir.ml.autograd.GradTensor;
import tech.kayys.tafkir.train.data.DataLoader;

/**
 * Tensor-backed dataset factories and label-encoding helpers.
 *
 * <p>This facade groups tensor-specific dataset construction separately from
 * the generic dataset API. Implementations remain delegated to DataLoader's
 * established factories until the underlying implementation is extracted.</p>
 */
public final class TensorDatasets {
    private TensorDatasets() {
    }

    /** Create a dataset from already encoded input and label tensors. */
    public static DataLoader.TensorDataset of(GradTensor inputs, GradTensor labels) {
        return DataLoader.tensorDataset(
                Objects.requireNonNull(inputs, "inputs must not be null"),
                Objects.requireNonNull(labels, "labels must not be null"));
    }

    /** Create a single-label classification dataset from integer class IDs. */
    public static DataLoader.TensorDataset classification(GradTensor inputs, int[] labels) {
        return DataLoader.classificationDataset(
                Objects.requireNonNull(inputs, "inputs must not be null"),
                Objects.requireNonNull(labels, "labels must not be null"));
    }

    /** Create a binary classification dataset from integer labels. */
    public static DataLoader.TensorDataset binary(GradTensor inputs, int[] labels) {
        return DataLoader.binaryDataset(
                Objects.requireNonNull(inputs, "inputs must not be null"),
                Objects.requireNonNull(labels, "labels must not be null"));
    }

    /** Create a multi-label binary dataset from integer indicator rows. */
    public static DataLoader.TensorDataset multiLabelBinary(GradTensor inputs, int[][] labels) {
        return DataLoader.binaryDataset(
                Objects.requireNonNull(inputs, "inputs must not be null"),
                Objects.requireNonNull(labels, "labels must not be null"));
    }

    /** Encode integer class IDs as a tensor. */
    public static GradTensor classLabels(int... labels) {
        return DataLoader.classLabels(Objects.requireNonNull(labels, "labels must not be null"));
    }

    /** Encode binary integer labels as a tensor. */
    public static GradTensor binaryLabels(int... labels) {
        return DataLoader.binaryLabels(Objects.requireNonNull(labels, "labels must not be null"));
    }

    /** Encode binary boolean labels as a tensor. */
    public static GradTensor binaryLabels(boolean... labels) {
        return DataLoader.binaryLabels(Objects.requireNonNull(labels, "labels must not be null"));
    }

    /** Encode binary floating-point labels as a tensor. */
    public static GradTensor binaryLabels(float... labels) {
        return DataLoader.binaryLabels(Objects.requireNonNull(labels, "labels must not be null"));
    }

    /** Compute inverse-frequency class weights from class IDs. */
    public static float[] classWeights(int... labels) {
        return DataLoader.classWeights(Objects.requireNonNull(labels, "labels must not be null"));
    }

    /** Compute inverse-frequency class weights for a fixed class count. */
    public static float[] classWeightsFor(int numClasses, int... labels) {
        return DataLoader.classWeightsFor(
                numClasses, Objects.requireNonNull(labels, "labels must not be null"));
    }

    /** Compute per-example weights for class-balanced sampling. */
    public static float[] classBalancedSampleWeights(int... labels) {
        return DataLoader.classBalancedSampleWeights(
                Objects.requireNonNull(labels, "labels must not be null"));
    }

    /** Compute per-example weights for binary-balanced sampling. */
    public static float[] binaryBalancedSampleWeights(int... labels) {
        return DataLoader.binaryBalancedSampleWeights(
                Objects.requireNonNull(labels, "labels must not be null"));
    }
}
