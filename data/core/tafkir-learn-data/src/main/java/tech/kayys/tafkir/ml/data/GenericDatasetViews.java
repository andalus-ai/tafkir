package tech.kayys.tafkir.ml.data;

import java.util.Objects;
import tech.kayys.tafkir.train.data.DatasetAdapters;

/**
 * Legacy dataset-view adapters.
 *
 * <p>All view algorithms are owned by the canonical {@code train.data}
 * implementation. This class only translates legacy record types and keeps
 * the historical method signatures source-compatible.</p>
 */
@Deprecated(forRemoval = false)
final class GenericDatasetViews {
    private GenericDatasetViews() {
    }

    static <L, R> Dataset<Dataset.Pair<L, R>> zip(
            Dataset<? extends L> left,
            Dataset<? extends R> right) {
        Objects.requireNonNull(left, "left must not be null");
        Objects.requireNonNull(right, "right must not be null");
        var canonical = tech.kayys.tafkir.train.data.Dataset.zip(
                DatasetAdapters.fromLegacy(left),
                DatasetAdapters.fromLegacy(right));
        return DatasetAdapters.toLegacy(canonical.map(pair ->
                new Dataset.Pair<>(pair.left(), pair.right())));
    }

    static <T> Dataset<Dataset.Indexed<T>> enumerate(Dataset<? extends T> source) {
        Objects.requireNonNull(source, "source must not be null");
        var canonical = DatasetAdapters.fromLegacy(source).enumerate();
        return DatasetAdapters.toLegacy(canonical.map(indexed ->
                new Dataset.Indexed<>(indexed.index(), indexed.value())));
    }

    static <T> Dataset<T> shard(Dataset<? extends T> source, int shardCount, int shardIndex) {
        Objects.requireNonNull(source, "source must not be null");
        return DatasetAdapters.toLegacy(DatasetAdapters.fromLegacy(source).shard(shardCount, shardIndex));
    }

    static <T> Dataset<T> shuffle(Dataset<? extends T> source, long seed) {
        Objects.requireNonNull(source, "source must not be null");
        return DatasetAdapters.toLegacy(DatasetAdapters.fromLegacy(source).shuffle(seed));
    }

    static <T> Dataset<T> sample(Dataset<? extends T> source, int count, long seed) {
        Objects.requireNonNull(source, "source must not be null");
        return DatasetAdapters.toLegacy(DatasetAdapters.fromLegacy(source).sample(count, seed));
    }

    static <T> Dataset<T> sampleWithReplacement(Dataset<? extends T> source, int count, long seed) {
        Objects.requireNonNull(source, "source must not be null");
        return DatasetAdapters.toLegacy(
                DatasetAdapters.fromLegacy(source).sampleWithReplacement(count, seed));
    }

    static <T> Dataset<T> take(Dataset<? extends T> source, int count) {
        Objects.requireNonNull(source, "source must not be null");
        return DatasetAdapters.toLegacy(DatasetAdapters.fromLegacy(source).take(count));
    }

    static <T> Dataset<T> drop(Dataset<? extends T> source, int count) {
        Objects.requireNonNull(source, "source must not be null");
        return DatasetAdapters.toLegacy(DatasetAdapters.fromLegacy(source).drop(count));
    }

    static <T> Dataset<T> slice(Dataset<? extends T> source, int fromInclusive, int toExclusive) {
        Objects.requireNonNull(source, "source must not be null");
        return DatasetAdapters.toLegacy(
                DatasetAdapters.fromLegacy(source).slice(fromInclusive, toExclusive));
    }

    static <T> Dataset<T> repeat(Dataset<? extends T> source, int times) {
        Objects.requireNonNull(source, "source must not be null");
        return DatasetAdapters.toLegacy(DatasetAdapters.fromLegacy(source).repeat(times));
    }

    static <T> Dataset<T> cache(Dataset<? extends T> source) {
        Objects.requireNonNull(source, "source must not be null");
        return DatasetAdapters.toLegacy(DatasetAdapters.fromLegacy(source).cache());
    }
}
