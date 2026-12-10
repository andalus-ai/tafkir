package tech.kayys.tafkir.integration.aljabr.distillation;

import java.util.Objects;
import java.util.function.Function;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.autograd.AutogradContext;
import tech.kayys.tafkir.trainer.api.distillation.TeacherExecutor;

/**
 * Runs an Aljabr teacher forward pass without recording an autograd graph.
 *
 * <p>The supplied function must execute the teacher in evaluation mode. The
 * returned tensor is owned by the caller of {@link #infer(Object)}. Teacher
 * parameters must not be included in the student's optimizer.</p>
 */
public final class AljabrTeacherExecutor<I> implements TeacherExecutor<I, Tensor> {
    private final Function<? super I, ? extends Tensor> forward;

    public AljabrTeacherExecutor(Function<? super I, ? extends Tensor> forward) {
        this.forward = Objects.requireNonNull(forward, "teacher forward function must not be null");
    }

    @Override
    public Tensor infer(I inputs) {
        try (AutogradContext.Scope ignored = AutogradContext.pauseRecording()) {
            Tensor output = Objects.requireNonNull(forward.apply(inputs), "teacher output must not be null");
            output.setRequiresGrad(false);
            return output;
        }
    }
}
