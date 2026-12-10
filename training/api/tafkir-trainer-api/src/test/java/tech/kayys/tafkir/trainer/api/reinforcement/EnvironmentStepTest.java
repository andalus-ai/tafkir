package tech.kayys.tafkir.trainer.api.reinforcement;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Map;
import org.junit.jupiter.api.Test;

class EnvironmentStepTest {

    @Test
    void distinguishesTerminalAndTruncatedEpisodes() {
        var terminal = new EnvironmentStep<>("terminal", 1.0, true, false, Map.of());
        var truncated = new EnvironmentStep<>("last", 0.5, false, true, Map.of());

        assertTrue(terminal.episodeFinished());
        assertFalse(truncated.terminated());
        assertTrue(truncated.episodeFinished());
    }

    @Test
    void rejectsNonFiniteRewardsAndCopiesInfo() {
        assertThrows(IllegalArgumentException.class,
                () -> new EnvironmentStep<>("state", Double.NaN, false, false, Map.of()));

        var mutable = new java.util.HashMap<String, Object>();
        mutable.put("source", "test");
        var step = new EnvironmentStep<>("state", 0.0, false, false, mutable);
        mutable.put("changed", true);

        assertEquals(Map.of("source", "test"), step.info());
        assertThrows(UnsupportedOperationException.class, () -> step.info().put("x", 1));
    }
}
