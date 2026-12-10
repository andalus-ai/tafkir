package tech.kayys.tafkir.trainer.api.reinforcement;

/** Maps an observation to an action decision. */
@FunctionalInterface
public interface Policy<O, A> {

    /**
     * Selects an action for the supplied observation.
     *
     * <p>Training policies may return log-probability and value estimates needed
     * by policy-gradient algorithms. Evaluation policies may omit both.</p>
     */
    ActionDecision<A> act(O observation, PolicyContext context);
}
