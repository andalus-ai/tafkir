package tech.kayys.tafkir.trainer.api.reinforcement;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

class TransitionTest {

    @Test
    void terminalTransitionsDoNotBootstrap() {
        var terminal = new Transition<>("s", "a", 1.0, "terminal", true, false);
        var timeLimit = new Transition<>("s", "a", 1.0, "last", false, true);

        assertTrue(terminal.episodeFinished());
        assertFalse(terminal.allowsBootstrapping());
        assertTrue(timeLimit.episodeFinished());
        assertTrue(timeLimit.allowsBootstrapping());
    }

    @Test
    void rejectsNonFiniteReward() {
        assertThrows(IllegalArgumentException.class,
                () -> new Transition<>("s", "a", Double.POSITIVE_INFINITY, "s2", false, false));
    }
}
