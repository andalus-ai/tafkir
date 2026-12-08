package tech.kayys.tafkir.ml.data;

import java.util.List;
import java.util.Objects;
import java.util.function.Function;
import tech.kayys.tafkir.train.data.DatasetAdapters;

/**
 * Legacy split adapters.
 *
 * <p>Split, fold, grouping, stratification, and time-series algorithms are
 * implemented once by the canonical {@code train.data} API. This class
 * translates result containers to the legacy public types.</p>
 */
@Deprecated(forRemoval = false)
final class GenericDatasetSplits {
    private GenericDatasetSplits() {
    }

    static <T> List<Dataset.Fold<T>> kFold(Dataset<T> dataset, int folds, long seed) {
        Objects.requireNonNull(dataset, "dataset must not be null");
        return folds(DatasetAdapters.fromLegacy(dataset).kFold(folds, seed));
    }

    static <T> List<Dataset.Fold<T>> repeatedKFold(
            Dataset<T> dataset, int folds, int repeats, long seed) {
        Objects.requireNonNull(dataset, "dataset must not be null");
        return folds(DatasetAdapters.fromLegacy(dataset).repeatedKFold(folds, repeats, seed));
    }

    static <T> List<Dataset.Fold<T>> timeSeriesSplit(Dataset<T> dataset, int splits) {
        Objects.requireNonNull(dataset, "dataset must not be null");
        return folds(DatasetAdapters.fromLegacy(dataset).timeSeriesSplit(splits));
    }

    static <T> List<Dataset.Fold<T>> timeSeriesSplit(
            Dataset<T> dataset, int splits, int validationSize, int gap, int maxTrainSize) {
        Objects.requireNonNull(dataset, "dataset must not be null");
        return folds(DatasetAdapters.fromLegacy(dataset)
                .timeSeriesSplit(splits, validationSize, gap, maxTrainSize));
    }

    static <T, K> Dataset.Split<T> groupSplit(
            Dataset<T> dataset, Function<? super T, ? extends K> groupExtractor,
            double trainFraction, long seed) {
        Objects.requireNonNull(dataset, "dataset must not be null");
        return split(DatasetAdapters.fromLegacy(dataset)
                .groupSplit(groupExtractor, trainFraction, seed));
    }

    static <T, K> Dataset.ThreeWaySplit<T> groupSplit(
            Dataset<T> dataset, Function<? super T, ? extends K> groupExtractor,
            double trainFraction, double validationFraction, long seed) {
        Objects.requireNonNull(dataset, "dataset must not be null");
        return split(DatasetAdapters.fromLegacy(dataset)
                .groupSplit(groupExtractor, trainFraction, validationFraction, seed));
    }

    static <T, K> List<Dataset.Fold<T>> groupKFold(
            Dataset<T> dataset, Function<? super T, ? extends K> groupExtractor,
            int folds, long seed) {
        Objects.requireNonNull(dataset, "dataset must not be null");
        return folds(DatasetAdapters.fromLegacy(dataset).groupKFold(groupExtractor, folds, seed));
    }

    static <T, K> List<Dataset.Fold<T>> repeatedGroupKFold(
            Dataset<T> dataset, Function<? super T, ? extends K> groupExtractor,
            int folds, int repeats, long seed) {
        Objects.requireNonNull(dataset, "dataset must not be null");
        return folds(DatasetAdapters.fromLegacy(dataset)
                .repeatedGroupKFold(groupExtractor, folds, repeats, seed));
    }

    static <T, K> Dataset.Split<T> stratifiedSplit(
            Dataset<T> dataset, Function<? super T, ? extends K> labelExtractor,
            double trainFraction, long seed) {
        Objects.requireNonNull(dataset, "dataset must not be null");
        return split(DatasetAdapters.fromLegacy(dataset)
                .stratifiedSplit(labelExtractor, trainFraction, seed));
    }

    static <T, K> Dataset.ThreeWaySplit<T> stratifiedSplit(
            Dataset<T> dataset, Function<? super T, ? extends K> labelExtractor,
            double trainFraction, double validationFraction, long seed) {
        Objects.requireNonNull(dataset, "dataset must not be null");
        return split(DatasetAdapters.fromLegacy(dataset)
                .stratifiedSplit(labelExtractor, trainFraction, validationFraction, seed));
    }

    static <T, K> List<Dataset.Fold<T>> stratifiedKFold(
            Dataset<T> dataset, Function<? super T, ? extends K> labelExtractor,
            int folds, long seed) {
        Objects.requireNonNull(dataset, "dataset must not be null");
        return folds(DatasetAdapters.fromLegacy(dataset)
                .stratifiedKFold(labelExtractor, folds, seed));
    }

    static <T, K> List<Dataset.Fold<T>> repeatedStratifiedKFold(
            Dataset<T> dataset, Function<? super T, ? extends K> labelExtractor,
            int folds, int repeats, long seed) {
        Objects.requireNonNull(dataset, "dataset must not be null");
        return folds(DatasetAdapters.fromLegacy(dataset)
                .repeatedStratifiedKFold(labelExtractor, folds, repeats, seed));
    }

    private static <T> Dataset.Split<T> split(
            tech.kayys.tafkir.train.data.Dataset.Split<T> source) {
        return new Dataset.Split<>(
                DatasetAdapters.toLegacy(source.train()),
                DatasetAdapters.toLegacy(source.validation()));
    }

    private static <T> Dataset.ThreeWaySplit<T> split(
            tech.kayys.tafkir.train.data.Dataset.ThreeWaySplit<T> source) {
        return new Dataset.ThreeWaySplit<>(
                DatasetAdapters.toLegacy(source.train()),
                DatasetAdapters.toLegacy(source.validation()),
                DatasetAdapters.toLegacy(source.test()));
    }

    private static <T> List<Dataset.Fold<T>> folds(
            List<tech.kayys.tafkir.train.data.Dataset.Fold<T>> source) {
        return source.stream()
                .map(fold -> new Dataset.Fold<>(
                        fold.foldIndex(),
                        fold.foldCount(),
                        DatasetAdapters.toLegacy(fold.train()),
                        DatasetAdapters.toLegacy(fold.validation())))
                .toList();
    }
}
