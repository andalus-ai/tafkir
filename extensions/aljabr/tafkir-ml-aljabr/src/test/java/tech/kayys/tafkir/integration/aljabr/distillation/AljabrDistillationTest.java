package tech.kayys.tafkir.integration.aljabr.distillation;

import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import tech.kayys.tafkir.trainer.api.distillation.DistillationBatch;
import tech.kayys.tafkir.trainer.api.distillation.LogitsDistillationConfig;

class AljabrDistillationTest {

    @Test
    void factoryRunsTeacherWithoutRecordingAndPreservesStudentGradients() {
        CpuBackend backend = new CpuBackend();
        Tensor input = TensorFactory.of(new float[] { 1.0f }, backend, 1, 1);
        Tensor teacherLogits = TensorFactory.of(new float[] { 2.0f, 0.0f }, backend, 1, 2);
        Tensor studentLogits = TensorFactory.of(new float[] { 0.0f, 1.0f }, backend, 1, 2);
        studentLogits.setRequiresGrad(true);
        Tensor loss = null;
        try {
            var step = AljabrDistillation.<Tensor>logits(
                    ignored -> teacherLogits,
                    ignored -> studentLogits,
                    new LogitsDistillationConfig(2.0, 1.0, 0.0));

            var result = step.execute(DistillationBatch.of(input));
            loss = result.loss();

            assertNotNull(result.outputs().teacher());
            assertNotNull(result.outputs().student());
            loss.backward();

            assertNotNull(studentLogits.grad());
            assertTrue(Math.abs(studentLogits.grad().toFloatArray()[0]) > 1.0e-6f);
            assertNull(teacherLogits.grad());
        } finally {
            if (loss != null) {
                loss.release();
            }
            studentLogits.release();
            teacherLogits.release();
            input.release();
            backend.close();
        }
    }
}
