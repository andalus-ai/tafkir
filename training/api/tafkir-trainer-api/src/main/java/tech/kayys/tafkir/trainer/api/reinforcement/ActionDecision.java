package tech.kayys.tafkir.trainer.api.reinforcement;

import java.util.Objects;
import java.util.OptionalDouble;

/**
 * Policy output plus optional statistics captured at action-selection time.
 *
 * @param action selected action
 * @param logProbability log probability of the selected action, when available
 * @param value value estimate for the observation, when available
 */
public record ActionDecision<A>(
        A action,
        OptionalDouble logProbability,
        OptionalDouble value) {

    public ActionDecision {
        Objects.requireNonNull(action, "action must not be null");
        logProbability = logProbability == null ? OptionalDouble.empty() : logProbability;
        value = value == null ? OptionalDouble.empty() : value;
        if (logProbability.isPresent() && !Double.isFinite(logProbability.getAsDouble())) {
            throw new IllegalArgumentException("logProbability must be finite");
        }
        if (value.isPresent() && !Double.isFinite(value.getAsDouble())) {
            throw new IllegalArgumentException("value must be finite");
        }
    }

    public static <A> ActionDecision<A> of(A action) {
        return new ActionDecision<>(action, OptionalDouble.empty(), OptionalDouble.empty());
    }

    public static <A> ActionDecision<A> withStatistics(A action, double logProbability, double value) {
        return new ActionDecision<>(action, OptionalDouble.of(logProbability), OptionalDouble.of(value));
    }
}
