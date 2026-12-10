package tech.kayys.tafkir.integration.aljabr.distillation;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class AljabrTeacherExecutorTest {

    @Test
    void teacherForwardDoesNotRecordAutogradGraph() {
        CpuBackend backend = new CpuBackend();
        Tensor teacherParameter = TensorFactory.of(new float[] { 2.0f }, backend, 1);
        Tensor input = TensorFactory.of(new float[] { 3.0f }, backend, 1);
        teacherParameter.setRequiresGrad(true);
        Tensor output = null;
        try {
            var executor = new AljabrTeacherExecutor<Tensor>(teacherParameter::mul);
            output = executor.infer(input);

            assertFalse(output.requiresGrad());
            assertNull(teacherParameter.grad());
        } finally {
            if (output != null) output.release();
            input.release();
            teacherParameter.release();
            backend.close();
        }
    }
}
