package tech.kayys.tafkir.trainer.api.distillation;

import java.util.Objects;

/** Result of one teacher/student forward-and-objective evaluation. */
public record DistillationStepResult<T, S, LOSS>(
        DistillationOutputs<T, S> outputs,
        LOSS loss) {
    public DistillationStepResult {
        Objects.requireNonNull(outputs, "outputs must not be null");
        Objects.requireNonNull(loss, "loss must not be null");
    }
}
