package tech.kayys.tafkir.train.data.tensor;

import java.util.Objects;
import tech.kayys.tafkir.ml.autograd.GradTensor;

/**
 * A tensor-backed supervised sample. Kept in a dedicated package so tensor
 * contracts can move to an optional Aljabr integration artifact independently
 * of generic dataset and loader APIs.
 */
public record TensorSample(GradTensor input, GradTensor label) {
    public TensorSample {
        Objects.requireNonNull(input, "input must not be null");
        Objects.requireNonNull(label, "label must not be null");
    }
}
