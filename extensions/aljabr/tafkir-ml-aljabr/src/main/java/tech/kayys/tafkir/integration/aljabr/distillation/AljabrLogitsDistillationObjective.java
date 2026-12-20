package tech.kayys.tafkir.integration.aljabr.distillation;

import java.util.Objects;
import java.util.Optional;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.tafkir.trainer.api.distillation.DistillationObjective;
import tech.kayys.tafkir.trainer.api.distillation.LogitsDistillationConfig;

/**
 * Aljabr-backed temperature-scaled KL objective for teacher/student logits.
 *
 * <p>The distillation term uses batch-mean KL reduction and the conventional
 * temperature-squared multiplier. Optional supervised targets are interpreted
 * as class indices and evaluated with Aljabr cross entropy. Padding/ignore
 * masks are not supported by this first version.</p>
 *
 * <p>Input logits and supervised targets are borrowed and are never released
 * by this objective. The returned loss tensor is owned by the caller;
 * intermediate tensors created here are released deterministically.</p>
 */
public final class AljabrLogitsDistillationObjective
        implements DistillationObjective<Tensor, Tensor, Tensor, Tensor> {

    private final LogitsDistillationConfig config;

    public AljabrLogitsDistillationObjective(LogitsDistillationConfig config) {
        this.config = Objects.requireNonNull(config, "config must not be null");
    }

    @Override
    public Tensor compute(
            Tensor teacherLogits,
            Tensor studentLogits,
            Optional<Tensor> supervisedTargets) {
        Objects.requireNonNull(teacherLogits, "teacher logits must not be null");
        Objects.requireNonNull(studentLogits, "student logits must not be null");
        Objects.requireNonNull(supervisedTargets, "supervisedTargets must not be null");

        if (!teacherLogits.shape().equals(studentLogits.shape())) {
            throw new IllegalArgumentException("teacher and student logits must have identical shapes: "
                    + teacherLogits.shape() + " != " + studentLogits.shape());
        }
        if (studentLogits.shape().rank() != 2 || studentLogits.shape().dim(0) <= 0
                || studentLogits.shape().dim(1) <= 0) {
            throw new IllegalArgumentException("logits must have shape [batch, classes] with non-empty dimensions");
        }
        if (config.supervisedWeight() > 0.0 && supervisedTargets.isEmpty()) {
            throw new IllegalArgumentException("supervised targets are required when supervisedWeight is positive");
        }

        Tensor result = null;
        if (config.distillationWeight() > 0.0) {
            Tensor rawDistillation = distillationLoss(teacherLogits, studentLogits);
            try {
                result = rawDistillation.mul((float) config.distillationWeight());
            } finally {
                rawDistillation.release();
            }
        }
        if (config.supervisedWeight() > 0.0) {
            Tensor supervised = studentLogits.crossEntropy(supervisedTargets.orElseThrow());
            try {
                Tensor weighted = supervised.mul((float) config.supervisedWeight());
                if (result == null) {
                    result = weighted;
                } else {
                    try {
                        Tensor combined = result.add(weighted);
                        result.release();
                        result = combined;
                    } finally {
                        weighted.release();
                    }
                }
            } finally {
                supervised.release();
            }
        }
        return Objects.requireNonNull(result, "objective produced no loss");
    }

    private Tensor distillationLoss(Tensor teacherLogits, Tensor studentLogits) {
        float temperature = (float) config.temperature();
        Tensor teacherScaled = teacherLogits.div(temperature);
        Tensor studentScaled = studentLogits.div(temperature);
        try {
            Tensor teacherLogProbabilities = teacherScaled.logSoftmax(-1);
            try {
                Tensor studentLogProbabilities = studentScaled.logSoftmax(-1);
                try {
                    Tensor teacherProbabilities = teacherLogProbabilities.exp();
                    try {
                        Tensor logDifference = teacherLogProbabilities.sub(studentLogProbabilities);
                        try {
                            Tensor weightedDifference = teacherProbabilities.mul(logDifference);
                            try {
                                Tensor summed = weightedDifference.sum();
                                try {
                                    Tensor batchMean = summed.div((float) studentLogits.shape().dim(0));
                                    try {
                                        return batchMean.mul(temperature * temperature);
                                    } finally {
                                        batchMean.release();
                                    }
                                } finally {
                                    summed.release();
                                }
                            } finally {
                                weightedDifference.release();
                            }
                        } finally {
                            logDifference.release();
                        }
                    } finally {
                        teacherProbabilities.release();
                    }
                } finally {
                    studentLogProbabilities.release();
                }
            } finally {
                teacherLogProbabilities.release();
            }
        } finally {
            studentScaled.release();
            teacherScaled.release();
        }
    }
}
