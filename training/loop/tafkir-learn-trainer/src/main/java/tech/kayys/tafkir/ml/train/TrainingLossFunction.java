package tech.kayys.tafkir.ml.train;

import tech.kayys.tafkir.ml.autograd.GradTensor;

/**
 * Loss contract used by trainer implementations.
 *
 * <p>The three-argument form exposes the original batch inputs to objectives
 * that need auxiliary forward passes (for example teacher inference,
 * contrastive pairs, or input-conditioned regularization). Existing
 * two-argument loss implementations remain source and binary compatible via
 * the default delegation.</p>
 */
@FunctionalInterface
public interface TrainingLossFunction {
    GradTensor compute(GradTensor predictions, GradTensor targets);

    /**
     * Computes a loss with access to the original model inputs.
     *
     * @param predictions output of the trainable model
     * @param targets supervised targets from the batch
     * @param inputs original inputs supplied to the model
     * @return differentiable scalar loss
     */
    default GradTensor compute(GradTensor predictions, GradTensor targets, GradTensor inputs) {
        return compute(predictions, targets);
    }
}
