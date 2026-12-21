package tech.kayys.tafkir.ml.autograd;

import tech.kayys.aljabr.core.tensor.Tensor;

import java.util.List;
import java.util.Objects;

/**
 * Compatibility helpers for autograd operations used by Tafkir training code.
 *
 * <p>Gradient semantics and tensor execution are owned by Aljabr. This class
 * intentionally accepts the Aljabr {@link Tensor} contract so callers do not
 * need a Tafkir-specific tensor wrapper.</p>
 */
public final class TafkirAutograd {

    private TafkirAutograd() {
    }

    public static void backward(Tensor loss) {
        Objects.requireNonNull(loss, "loss").backward();
    }

    public static void backward(Tensor loss, Tensor seedGrad) {
        Objects.requireNonNull(loss, "loss");
        loss.setGrad(Objects.requireNonNull(seedGrad, "seedGrad"));
        loss.backward();
    }

    public static void zeroGrad(List<? extends Tensor> parameters) {
        Objects.requireNonNull(parameters, "parameters");
        for (Tensor parameter : parameters) {
            Objects.requireNonNull(parameter, "parameter");
            if (parameter.requiresGrad()) {
                parameter.setGrad(null);
            }
        }
    }
}
