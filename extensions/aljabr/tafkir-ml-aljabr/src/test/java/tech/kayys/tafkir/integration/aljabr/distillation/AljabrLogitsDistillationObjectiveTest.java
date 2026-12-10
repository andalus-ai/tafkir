package tech.kayys.tafkir.integration.aljabr.distillation;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import tech.kayys.tafkir.trainer.api.distillation.LogitsDistillationConfig;

class AljabrLogitsDistillationObjectiveTest {

    @Test
    void computesTemperatureScaledBatchMeanKlAndBackpropagatesToStudent() {
        CpuBackend backend = new CpuBackend();
        Tensor teacher = TensorFactory.of(new float[] { 2.0f, 0.0f }, backend, 1, 2);
        Tensor student = TensorFactory.of(new float[] { 0.0f, 1.0f }, backend, 1, 2);
        student.setRequiresGrad(true);
        Tensor loss = null;
        try {
            var objective = new AljabrLogitsDistillationObjective(
                    new LogitsDistillationConfig(2.0, 1.0, 0.0));
            loss = objective.compute(teacher, student, java.util.Optional.empty());

            double teacherP0 = softmaxProbability(1.0, 0.0);
            double teacherP1 = 1.0 - teacherP0;
            double studentP0 = softmaxProbability(0.0, 0.5);
            double studentP1 = 1.0 - studentP0;
            double expected = 4.0 * (teacherP0 * Math.log(teacherP0 / studentP0)
                    + teacherP1 * Math.log(teacherP1 / studentP1));

            assertEquals(expected, loss.item(), 1.0e-5);
            loss.backward();
            assertNotNull(student.grad());
            assertTrue(Math.abs(student.grad().toFloatArray()[0]) > 1.0e-6f);
            assertNull(teacher.grad());
        } finally {
            if (loss != null) loss.release();
            student.release();
            teacher.release();
            backend.close();
        }
    }

    @Test
    void combinesDistillationAndSupervisedCrossEntropy() {
        CpuBackend backend = new CpuBackend();
        Tensor teacher = TensorFactory.of(new float[] { 2.0f, 0.0f }, backend, 1, 2);
        Tensor student = TensorFactory.of(new float[] { 0.0f, 1.0f }, backend, 1, 2);
        Tensor targets = TensorFactory.of(new int[] { 0 }, backend, 1);
        Tensor loss = null;
        try {
            var objective = new AljabrLogitsDistillationObjective(
                    new LogitsDistillationConfig(2.0, 0.25, 0.75));
            loss = objective.compute(teacher, student, java.util.Optional.of(targets));

            double teacherP0 = softmaxProbability(1.0, 0.0);
            double teacherP1 = 1.0 - teacherP0;
            double studentP0 = softmaxProbability(0.0, 0.5);
            double studentP1 = 1.0 - studentP0;
            double kl = 4.0 * (teacherP0 * Math.log(teacherP0 / studentP0)
                    + teacherP1 * Math.log(teacherP1 / studentP1));
            double crossEntropy = Math.log(Math.exp(0.0) + Math.exp(1.0)) - 0.0;
            assertEquals(0.25 * kl + 0.75 * crossEntropy, loss.item(), 1.0e-5);
        } finally {
            if (loss != null) loss.release();
            targets.release();
            student.release();
            teacher.release();
            backend.close();
        }
    }

    @Test
    void rejectsNonMatrixLogitsBeforeComputingLoss() {
        CpuBackend backend = new CpuBackend();
        Tensor teacher = TensorFactory.of(new float[] { 1.0f, 0.0f }, backend, 2);
        Tensor student = TensorFactory.of(new float[] { 0.0f, 1.0f }, backend, 2);
        try {
            var objective = new AljabrLogitsDistillationObjective(LogitsDistillationConfig.defaults());
            org.junit.jupiter.api.Assertions.assertThrows(
                    IllegalArgumentException.class,
                    () -> objective.compute(teacher, student, java.util.Optional.empty()));
        } finally {
            student.release();
            teacher.release();
            backend.close();
        }
    }

    private static double softmaxProbability(double first, double second) {
        double max = Math.max(first, second);
        double firstExp = Math.exp(first - max);
        double secondExp = Math.exp(second - max);
        return firstExp / (firstExp + secondExp);
    }
}
