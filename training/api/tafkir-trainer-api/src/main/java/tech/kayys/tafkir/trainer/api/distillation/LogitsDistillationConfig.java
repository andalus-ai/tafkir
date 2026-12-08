package tech.kayys.tafkir.trainer.api.distillation;

/**
 * Validated configuration for the common logits-distillation objective.
 *
 * <p>This is configuration only; the numerical KL implementation belongs to
 * the Aljabr integration.</p>
 */
public record LogitsDistillationConfig(
        double temperature,
        double distillationWeight,
        double supervisedWeight) {

    public LogitsDistillationConfig {
        if (!Double.isFinite(temperature) || temperature <= 0.0) {
            throw new IllegalArgumentException("temperature must be finite and greater than zero");
        }
        requireNonNegativeFinite(distillationWeight, "distillationWeight");
        requireNonNegativeFinite(supervisedWeight, "supervisedWeight");
        if (distillationWeight == 0.0 && supervisedWeight == 0.0) {
            throw new IllegalArgumentException("at least one objective weight must be greater than zero");
        }
    }

    public static LogitsDistillationConfig defaults() {
        return new LogitsDistillationConfig(2.0, 0.5, 0.5);
    }

    private static void requireNonNegativeFinite(double value, String name) {
        if (!Double.isFinite(value) || value < 0.0) {
            throw new IllegalArgumentException(name + " must be finite and non-negative");
        }
    }
}
