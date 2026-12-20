package tech.kayys.tafkir.train.data.tensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;
import org.junit.jupiter.api.Test;
import tech.kayys.tafkir.ml.autograd.GradTensor;

class TensorCollationTest {
    @Test
    void collatesSamplesDirectlyIntoTensorBatchContract() {
        var samples = List.of(
                new TensorSample(
                        GradTensor.of(new float[] {1f, 2f}, 2),
                        GradTensor.of(new float[] {0f}, 1)),
                new TensorSample(
                        GradTensor.of(new float[] {3f, 4f}, 2),
                        GradTensor.of(new float[] {1f}, 1)));

        var batch = TensorDataLoaders.tensorBatchCollate().apply(samples);

        assertArrayEquals(new float[] {1f, 2f, 3f, 4f}, batch.inputs().data(), 1e-6f);
        assertArrayEquals(new float[] {0f, 1f}, batch.labels().data(), 1e-6f);
        assertEquals(2, batch.inputs().shape()[0]);
    }

    @Test
    void padsVariableLengthTensorSamplesAndBuildsMasks() {
        var samples = List.of(
                new TensorSample(
                        GradTensor.of(new float[] {1f, 2f}, 2),
                        GradTensor.of(new float[] {0f, 1f}, 2)),
                new TensorSample(
                        GradTensor.of(new float[] {3f}, 1),
                        GradTensor.of(new float[] {1f}, 1)));

        var batch = TensorDataLoaders.tensorPaddedBatchCollate(0f, -100f).apply(samples);

        assertArrayEquals(new float[] {1f, 2f, 3f, 0f}, batch.inputs().data(), 1e-6f);
        assertArrayEquals(new float[] {0f, 1f, 1f, -100f}, batch.labels().data(), 1e-6f);
        assertArrayEquals(new float[] {1f, 1f, 1f, 0f}, batch.inputMask().data(), 1e-6f);
        assertArrayEquals(new float[] {1f, 1f, 1f, 0f}, batch.labelMask().data(), 1e-6f);
        assertArrayEquals(new int[] {2, 1}, batch.inputLengths());
        assertArrayEquals(new int[] {2, 1}, batch.labelLengths());
    }

    @Test
    void rejectsEmptyBatchesAndIncompatibleTrailingDimensions() {
        assertThrows(IllegalArgumentException.class,
                () -> TensorDataLoaders.tensorBatchCollate().apply(List.of()));

        var incompatible = List.of(
                new TensorSample(
                        GradTensor.of(new float[] {1f, 2f}, 2),
                        GradTensor.of(new float[] {0f}, 1)),
                new TensorSample(
                        GradTensor.of(new float[] {3f, 4f, 5f}, 3),
                        GradTensor.of(new float[] {1f}, 1)));
        assertThrows(IllegalArgumentException.class,
                () -> TensorDataLoaders.tensorPaddedBatchCollate(0f, 0f).apply(incompatible));
    }
}
