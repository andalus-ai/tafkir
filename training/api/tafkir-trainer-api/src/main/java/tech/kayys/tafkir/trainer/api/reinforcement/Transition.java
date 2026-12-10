package tech.kayys.tafkir.trainer.api.reinforcement;

import java.util.Objects;

/**
 * One environment transition suitable for rollout or replay storage.
 *
 * <p>{@code terminated} and {@code truncated} are kept separate: terminal
 * states do not bootstrap, while time-limit truncations may bootstrap from
 * the final observation. Episode collection ends for either condition.</p>
 */
public record Transition<O, A>(
        O observation,
        A action,
        double reward,
        O nextObservation,
        boolean terminated,
        boolean truncated) {

    public Transition {
        Objects.requireNonNull(observation, "observation must not be null");
        Objects.requireNonNull(action, "action must not be null");
        Objects.requireNonNull(nextObservation, "nextObservation must not be null");
        if (!Double.isFinite(reward)) {
            throw new IllegalArgumentException("reward must be finite");
        }
    }

    public boolean episodeFinished() {
        return terminated || truncated;
    }

    /** Whether value-based targets may bootstrap from the next observation. */
    public boolean allowsBootstrapping() {
        return !terminated;
    }
}
