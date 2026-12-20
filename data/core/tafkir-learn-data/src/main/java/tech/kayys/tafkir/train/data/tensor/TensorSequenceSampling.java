package tech.kayys.tafkir.train.data.tensor;

import tech.kayys.tafkir.ml.autograd.GradTensor;
import tech.kayys.tafkir.train.data.Dataset;
import tech.kayys.tafkir.train.data.LengthBucketBatchSampler;
import tech.kayys.tafkir.train.data.TokenBudgetBatchSampler;

import java.util.Objects;
import java.util.function.ToIntFunction;

/**
 * Tensor-oriented sequence length and variable-size batch sampling entry points.
 *
 * <p>This facade gives tensor training code a stable home for sequence-aware
 * sampling while delegating all algorithms and validation to the canonical
 * data implementation. Existing {@code DataLoader} methods remain compatible.</p>
 */
public final class TensorSequenceSampling {
    private TensorSequenceSampling() {
    }

    public static int sequenceLength(GradTensor tensor) {
        return tech.kayys.tafkir.train.data.DataLoader.sequenceLength(
                Objects.requireNonNull(tensor, "tensor must not be null"));
    }

    public static <T> int[] lengths(
            Dataset<? extends T> dataset,
            ToIntFunction<? super T> lengthExtractor) {
        return tech.kayys.tafkir.train.data.DataLoader.sequenceLengths(dataset, lengthExtractor);
    }

    public static ToIntFunction<Dataset.Sample> sampleInputLength() {
        return tech.kayys.tafkir.train.data.DataLoader.sampleInputLength();
    }

    public static ToIntFunction<Dataset.Sample> sampleLabelLength() {
        return tech.kayys.tafkir.train.data.DataLoader.sampleLabelLength();
    }

    public static int[] sampleInputLengths(Dataset<? extends Dataset.Sample> dataset) {
        return tech.kayys.tafkir.train.data.DataLoader.sampleInputLengths(dataset);
    }

    public static int[] sampleLabelLengths(Dataset<? extends Dataset.Sample> dataset) {
        return tech.kayys.tafkir.train.data.DataLoader.sampleLabelLengths(dataset);
    }

    public static LengthBucketBatchSampler lengthBucket(
            int[] lengths, int batchSize, long seed) {
        return tech.kayys.tafkir.train.data.DataLoader.lengthBucketBatchSampler(lengths, batchSize, seed);
    }

    public static <T> LengthBucketBatchSampler lengthBucket(
            Dataset<? extends T> dataset,
            ToIntFunction<? super T> lengthExtractor,
            int batchSize,
            long seed) {
        return tech.kayys.tafkir.train.data.DataLoader.lengthBucketBatchSampler(
                dataset, lengthExtractor, batchSize, seed);
    }

    public static LengthBucketBatchSampler lengthBucket(
            int[] lengths, int batchSize, boolean dropLast, long seed) {
        return tech.kayys.tafkir.train.data.DataLoader.lengthBucketBatchSampler(
                lengths, batchSize, dropLast, seed);
    }

    public static LengthBucketBatchSampler lengthBucket(
            int[] lengths,
            int batchSize,
            int bucketSizeMultiplier,
            boolean shuffleBatches,
            boolean shuffleWithinBuckets,
            boolean dropLast,
            long seed) {
        return tech.kayys.tafkir.train.data.DataLoader.lengthBucketBatchSampler(
                lengths, batchSize, bucketSizeMultiplier, shuffleBatches,
                shuffleWithinBuckets, dropLast, seed);
    }

    public static TokenBudgetBatchSampler tokenBudget(int[] lengths, int maxTokens, long seed) {
        return tech.kayys.tafkir.train.data.DataLoader.tokenBudgetBatchSampler(lengths, maxTokens, seed);
    }

    public static <T> TokenBudgetBatchSampler tokenBudget(
            Dataset<? extends T> dataset,
            ToIntFunction<? super T> lengthExtractor,
            int maxTokens,
            long seed) {
        return tech.kayys.tafkir.train.data.DataLoader.tokenBudgetBatchSampler(
                dataset, lengthExtractor, maxTokens, seed);
    }

    public static TokenBudgetBatchSampler tokenBudget(
            int[] lengths, int maxTokens, int maxExamples, long seed) {
        return tech.kayys.tafkir.train.data.DataLoader.tokenBudgetBatchSampler(
                lengths, maxTokens, maxExamples, seed);
    }

    public static TokenBudgetBatchSampler tokenBudget(
            int[] lengths,
            int maxTokens,
            int maxExamples,
            boolean shuffleBatches,
            boolean shuffleWithinBatches,
            long seed) {
        return tech.kayys.tafkir.train.data.DataLoader.tokenBudgetBatchSampler(
                lengths, maxTokens, maxExamples, shuffleBatches, shuffleWithinBatches, seed);
    }
}
