package tech.kayys.tafkir.trainer.api.distillation;

import java.util.Objects;

/**
 * Keeps teacher and student outputs distinct; implementations may use tensors
 * or richer structured model outputs.
 */
public record DistillationOutputs<T, S>(T teacher, S student) {
    public DistillationOutputs {
        Objects.requireNonNull(teacher, "teacher output must not be null");
        Objects.requireNonNull(student, "student output must not be null");
    }
}
