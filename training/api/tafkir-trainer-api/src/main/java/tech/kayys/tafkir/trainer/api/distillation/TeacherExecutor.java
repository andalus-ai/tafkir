package tech.kayys.tafkir.trainer.api.distillation;

/**
 * Executes the teacher side of a distillation step.
 *
 * <p>Implementations must run the teacher in evaluation/inference mode, prevent
 * gradient recording for the teacher forward pass, and must not update teacher
 * parameters or mutable training state.</p>
 */
@FunctionalInterface
public interface TeacherExecutor<I, O> {
    O infer(I inputs);
}
