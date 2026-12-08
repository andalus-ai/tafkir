/**
 * Legacy dataset API retained for source migration compatibility.
 *
 * <p>New training code should use {@code tech.kayys.tafkir.train.data}.
 * Convert existing datasets with
 * {@link tech.kayys.tafkir.train.data.DatasetAdapters#fromLegacy(
 * tech.kayys.tafkir.ml.data.Dataset)}. The legacy API remains available
 * while callers migrate; it is not the place for new capabilities.</p>
 */
@Deprecated(forRemoval = false)
package tech.kayys.tafkir.ml.data;
