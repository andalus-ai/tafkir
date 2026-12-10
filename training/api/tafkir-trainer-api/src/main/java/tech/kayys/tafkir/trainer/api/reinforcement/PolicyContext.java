package tech.kayys.tafkir.trainer.api.reinforcement;

/**
 * Immutable context supplied to a policy for reproducible action selection.
 *
 * @param training whether the policy is being used for training/exploration
 * @param episodeIndex zero-based episode index
 * @param stepIndex zero-based step index within the episode
 * @param seed deterministic seed assigned to this decision
 */
public record PolicyContext(
        boolean training,
        long episodeIndex,
        long stepIndex,
        long seed) {

    public PolicyContext {
        if (episodeIndex < 0) {
            throw new IllegalArgumentException("episodeIndex must be non-negative");
        }
        if (stepIndex < 0) {
            throw new IllegalArgumentException("stepIndex must be non-negative");
        }
    }
}
