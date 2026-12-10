package tech.kayys.tafkir.trainer.api.reinforcement;

/**
 * A stateful interaction boundary for reinforcement-learning environments.
 *
 * <p>The environment is deliberately independent of tensors, models, and any
 * particular RL algorithm. Implementations own their state and must document
 * whether they are safe for concurrent use.</p>
 */
public interface Environment<O, A> extends AutoCloseable {

    /** Resets the environment and returns the initial observation. */
    O reset();

    /** Applies an action and returns the resulting observation and reward. */
    EnvironmentStep<O> step(A action);

    /** Releases environment-owned resources. */
    @Override
    default void close() {
        // Most in-memory environments have no resources to release.
    }
}
