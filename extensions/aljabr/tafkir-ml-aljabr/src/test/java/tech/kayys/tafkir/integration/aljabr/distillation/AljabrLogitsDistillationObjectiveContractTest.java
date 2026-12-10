package tech.kayys.tafkir.integration.aljabr.distillation;

import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.tafkir.trainer.api.distillation.LogitsDistillationConfig;

class AljabrLogitsDistillationObjectiveContractTest {

    @Test
    void rejectsNullConfiguration() {
        assertThrows(NullPointerException.class, () -> new AljabrLogitsDistillationObjective(null));
    }

    @Test
    void rejectsNullTeacherLogitsBeforeTensorOperations() {
        var objective = new AljabrLogitsDistillationObjective(LogitsDistillationConfig.defaults());
        assertThrows(NullPointerException.class, () -> objective.compute(null, null, java.util.Optional.empty()));
    }

    @Test
    void rejectsNullStudentLogitsBeforeTensorOperations() {
        var objective = new AljabrLogitsDistillationObjective(LogitsDistillationConfig.defaults());
        assertThrows(NullPointerException.class,
                () -> objective.compute(Tensor.of(new float[] {1f, 0f}, 1, 2), null, java.util.Optional.empty()));
    }
}
