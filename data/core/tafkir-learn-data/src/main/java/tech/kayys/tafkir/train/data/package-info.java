/**
 * Canonical Tafkir training-data API.
 *
 * <p>This package owns generic dataset views, splitting, sampling, batching,
 * and data iteration. New code should use this namespace rather than the
 * deprecated {@code tech.kayys.tafkir.ml.data} compatibility namespace.</p>
 *
 * <p>The current artifact is transitional: some public types in this package,
 * notably {@link tech.kayys.tafkir.train.data.Dataset.Sample} and tensor-backed
 * {@link tech.kayys.tafkir.train.data.DataLoader} factories, still expose
 * Aljabr/autograd types. Do not assume this package is independently usable
 * without the tensor dependency until the generic API extraction is complete.</p>
 */
package tech.kayys.tafkir.train.data;
