package tech.kayys.tafkir.trainer.api.distillation;

/**
 * Executes the trainable student forward pass.
 *
 * <p>Implementations must preserve the compute backend's gradient-tracking
 * semantics so the objective can propagate gradients into student parameters.</p>
 */
@FunctionalInterface
public interface StudentExecutor<I, O> {
    O forward(I inputs);
}
