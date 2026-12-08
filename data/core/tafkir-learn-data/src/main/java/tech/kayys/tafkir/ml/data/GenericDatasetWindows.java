package tech.kayys.tafkir.ml.data;

import java.util.Objects;
import tech.kayys.tafkir.train.data.DatasetAdapters;

/**
 * Legacy window API adapter.
 *
 * <p>Window construction and validation are implemented by the canonical
 * {@code train.data} API. This class only translates the legacy result type
 * so existing callers retain their source-compatible contract.</p>
 */
@Deprecated(forRemoval = false)
final class GenericDatasetWindows {
    private GenericDatasetWindows() {
    }

    static <T> Dataset<Dataset.Window<T>> windowed(
            Dataset<T> source,
            int inputSize,
            int targetSize,
            int stride) {
        Objects.requireNonNull(source, "source must not be null");
        tech.kayys.tafkir.train.data.Dataset<tech.kayys.tafkir.train.data.Dataset.Window<T>> windows =
                DatasetAdapters.fromLegacy(source).windowed(inputSize, targetSize, stride);
        return DatasetAdapters.toLegacy(windows.map(window ->
                new Dataset.Window<>(window.inputs(), window.targets())));
    }
}
