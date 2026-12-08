package tech.kayys.tafkir.trainer.api.distillation;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class DistillationStepTest {

    @Test
    void executesTeacherThenStudentAndPassesSupervisedTargetsToObjective() {
        List<String> order = new ArrayList<>();
        DistillationStep<String, String, String, String, String> step = new DistillationStep<>(
                input -> {
                    order.add("teacher");
                    return "teacher:" + input;
                },
                input -> {
                    order.add("student");
                    return "student:" + input;
                },
                (teacher, student, targets) -> {
                    order.add("objective");
                    assertTrue(targets.isPresent());
                    assertEquals("label", targets.orElseThrow());
                    return teacher + "|" + student;
                });

        DistillationStepResult<String, String, String> result =
                step.execute(DistillationBatch.supervised("input", "label"));

        assertEquals(List.of("teacher", "student", "objective"), order);
        assertEquals("teacher:input", result.outputs().teacher());
        assertEquals("student:input", result.outputs().student());
        assertEquals("teacher:input|student:input", result.loss());
    }

    @Test
    void supportsUnlabelledBatches() {
        DistillationStep<String, String, String, String, Boolean> step =
                new DistillationStep<>(
                        input -> "teacher",
                        input -> "student",
                        (teacher, student, targets) -> targets.isEmpty());

        assertTrue(step.execute(DistillationBatch.of("input")).loss());
        assertFalse(DistillationBatch.of("input").supervisedTargets().isPresent());
    }
}
