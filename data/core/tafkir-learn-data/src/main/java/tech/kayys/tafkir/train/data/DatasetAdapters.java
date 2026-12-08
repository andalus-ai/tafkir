package tech.kayys.tafkir.train.data;

import java.util.Objects;

/**
 * Explicit bridges between the legacy {@code tech.kayys.tafkir.ml.data}
 * namespace and the canonical training data API.
 *
 * <p>New training code should use {@link Dataset} directly. These adapters
 * allow existing integrations to migrate incrementally without maintaining
 * a second data pipeline.</p>
 */
public final class DatasetAdapters {

    private DatasetAdapters() {
    }

    /**
     * Views a legacy dataset through the canonical training dataset contract.
     * The returned view is lazy: each element is read from the source on demand.
     *
     * @param source legacy dataset
     * @param <T> sample type
     * @return canonical dataset view
     */
    public static <T> Dataset<T> fromLegacy(
            tech.kayys.tafkir.ml.data.Dataset<? extends T> source) {
        Objects.requireNonNull(source, "source must not be null");
        return new Dataset<>() {
            @Override
            public int size() {
                return source.size();
            }

            @Override
            public T get(int index) {
                return source.get(index);
            }
        };
    }

    /**
     * Exposes a canonical dataset through the legacy namespace.
     * The returned view is lazy and does not copy sample data.
     *
     * @param source canonical dataset
     * @param <T> sample type
     * @return legacy dataset view
     */
    public static <T> tech.kayys.tafkir.ml.data.Dataset<T> toLegacy(
            Dataset<? extends T> source) {
        Objects.requireNonNull(source, "source must not be null");
        return new tech.kayys.tafkir.ml.data.Dataset<>() {
            @Override
            public int size() {
                return source.size();
            }

            @Override
            public T get(int index) {
                return source.get(index);
            }
        };
    }
}
