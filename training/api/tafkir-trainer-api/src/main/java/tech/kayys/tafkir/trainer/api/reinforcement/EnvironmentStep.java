package tech.kayys.tafkir.trainer.api.reinforcement;

import java.util.Map;
import java.util.Objects;

/**
 * Result of one environment interaction.
 *
 * @param observation observation after applying the action
 * @param reward scalar reward produced by the transition
 * @param terminated whether the task reached a terminal state
 * @param truncated whether the episode ended due to an external limit
 * @param info optional implementation-defined diagnostic values
 */
public record EnvironmentStep<O>(
        O observation,
        double reward,
        boolean terminated,
        boolean truncated,
        Map<String, Object> info) {

    public EnvironmentStep {
        Objects.requireNonNull(observation, "observation must not be null");
        if (!Double.isFinite(reward)) {
            throw new IllegalArgumentException("reward must be finite");
        }
        info = info == null ? Map.of() : Map.copyOf(info);
    }

    /** Whether collection should reset the environment before another action. */
    public boolean episodeFinished() {
        return terminated || truncated;
    }
}
