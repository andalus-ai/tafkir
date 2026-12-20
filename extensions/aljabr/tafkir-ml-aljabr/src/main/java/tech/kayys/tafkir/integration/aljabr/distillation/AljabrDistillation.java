package tech.kayys.tafkir.integration.aljabr.distillation;

import java.util.Objects;
import java.util.function.Function;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.tafkir.trainer.api.distillation.DistillationStep;
import tech.kayys.tafkir.trainer.api.distillation.LogitsDistillationConfig;

/**
 * Convenience entry points for composing Aljabr-backed distillation steps.
 *
 * <p>This factory deliberately creates a single-batch step, not a second
 * training loop. The caller owns optimizer updates, backward execution,
 * checkpointing, and epoch lifecycle. Use the canonical Tafkir trainer when
 * its model/tensor contracts match the selected Aljabr integration.</p>
 */
public final class AljabrDistillation {
    private AljabrDistillation() {
    }

    /**
     * Creates a logits-distillation step with an inference-only teacher pass
     * and a gradient-tracked student pass.
     *
     * <p>The supplied teacher forward function must put the teacher model in
     * evaluation mode. Teacher parameters must not be part of the student's
     * optimizer. The returned step result owns neither output tensor nor loss;
     * the caller must release those tensors according to Aljabr's ownership
     * contract after backward and any required metric extraction.</p>
     *
     * @param teacherForward teacher model forward function
     * @param studentForward trainable student model forward function
     * @param config validated logits-distillation configuration
     * @param <I> input type shared by teacher and student
     * @return a reusable single-batch distillation step
     */
    public static <I> DistillationStep<I, Tensor, Tensor, Tensor, Tensor> logits(
            Function<? super I, ? extends Tensor> teacherForward,
            Function<? super I, ? extends Tensor> studentForward,
            LogitsDistillationConfig config) {
        Objects.requireNonNull(teacherForward, "teacherForward must not be null");
        Objects.requireNonNull(studentForward, "studentForward must not be null");
        Objects.requireNonNull(config, "config must not be null");

        return new DistillationStep<>(
                new AljabrTeacherExecutor<>(teacherForward),
                inputs -> Objects.requireNonNull(
                        studentForward.apply(inputs), "student output must not be null"),
                new AljabrLogitsDistillationObjective(config));
    }
}
