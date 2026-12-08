package tech.kayys.tafkir.trainer.api.distillation;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class LogitsDistillationConfigTest {

    @Test
    void acceptsPositiveTemperatureAndIndependentWeights() {
        LogitsDistillationConfig config = new LogitsDistillationConfig(4.0, 0.7, 0.3);

        assertEquals(4.0, config.temperature());
        assertEquals(0.7, config.distillationWeight());
        assertEquals(0.3, config.supervisedWeight());
    }

    @Test
    void rejectsInvalidTemperatureAndWeights() {
        assertThrows(IllegalArgumentException.class,
                () -> new LogitsDistillationConfig(0.0, 0.5, 0.5));
        assertThrows(IllegalArgumentException.class,
                () -> new LogitsDistillationConfig(Double.NaN, 0.5, 0.5));
        assertThrows(IllegalArgumentException.class,
                () -> new LogitsDistillationConfig(2.0, -0.1, 0.5));
        assertThrows(IllegalArgumentException.class,
                () -> new LogitsDistillationConfig(2.0, 0.0, 0.0));
    }
}
