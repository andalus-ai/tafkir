package tech.kayys.tafkir.integration.aljabr.distillation;

import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Optional;

import org.junit.jupiter.api.Test;

import tech.kayys.tafkir.trainer.api.distillation.LogitsDistillationConfig;

class AljabrLogitsDistillationObjectiveContractTest {

    @Test
    void rejectsNullConfiguration() {
        assertThrows(NullPointerException.class, () -> new AljabrLogitsDistillationObjective(null));
    }

    @Test
    void rejectsNullTeacherLogitsBeforeTensorOperations() {
        var objective = new AljabrLogitsDistillationObjective(LogitsDistillationConfig.defaults());
        assertThrows(NullPointerException.class, () -> objective.compute(null, null, Optional.empty()));
    }
}
