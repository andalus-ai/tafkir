package tech.kayys.tafkir.trainer.api.distillation;

import java.util.Objects;
import java.util.Optional;

/**
 * One distillation example or batch.
 *
 * @param inputs model inputs shared by teacher and student
 * @param supervisedTargets optional ground-truth targets for the student loss
 */
public record DistillationBatch<I, L>(I inputs, Optional<L> supervisedTargets) {
    public DistillationBatch {
        Objects.requireNonNull(inputs, "inputs must not be null");
        supervisedTargets = supervisedTargets == null ? Optional.empty() : supervisedTargets;
    }

    public static <I, L> DistillationBatch<I, L> of(I inputs) {
        return new DistillationBatch<>(inputs, Optional.empty());
    }

    public static <I, L> DistillationBatch<I, L> supervised(I inputs, L targets) {
        return new DistillationBatch<>(inputs, Optional.of(Objects.requireNonNull(targets, "targets must not be null")));
    }
}
