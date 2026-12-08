package tech.kayys.tafkir.trainer.api.distillation;

import java.util.Optional;

/**
 * Computes a backend-specific distillation loss from separate teacher and
 * student outputs and optional supervised targets.
 *
 * <p>The returned loss type is intentionally generic: tensor/autograd
 * semantics belong to the selected compute integration, not this API module.</p>
 */
@FunctionalInterface
public interface DistillationObjective<T, S, L, LOSS> {
    LOSS compute(T teacherOutput, S studentOutput, Optional<L> supervisedTargets);
}
