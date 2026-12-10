package tech.kayys.tafkir.trainer.api.reinforcement;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

class ActionDecisionTest {

    @Test
    void supportsSimpleAndPolicyGradientDecisions() {
        assertEquals("left", ActionDecision.of("left").action());

        var decision = ActionDecision.withStatistics("right", -0.25, 0.8);
        assertEquals(-0.25, decision.logProbability().orElseThrow());
        assertEquals(0.8, decision.value().orElseThrow());
    }

    @Test
    void rejectsInvalidStatistics() {
        assertThrows(IllegalArgumentException.class,
                () -> ActionDecision.withStatistics("left", Double.NaN, 0.0));
    }
}
