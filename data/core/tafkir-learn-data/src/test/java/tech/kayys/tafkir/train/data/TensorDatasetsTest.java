package tech.kayys.tafkir.train.data;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;
import tech.kayys.tafkir.ml.autograd.GradTensor;
import tech.kayys.tafkir.train.data.tensor.TensorDatasets;

class TensorDatasetsTest {
    @Test
    void tensorDatasetFacadeBuildsPairedAndClassificationDatasets() {
        GradTensor inputs = GradTensor.of(new float[] {1f, 2f, 3f, 4f}, 2, 2);

        var paired = TensorDatasets.of(
                inputs,
                GradTensor.of(new float[] {0f, 1f}, 2));
        var classified = TensorDatasets.classification(inputs, new int[] {1, 0});

        assertEquals(2, paired.size());
        assertEquals(2, classified.size());
        assertArrayEquals(new float[] {1f, 2f}, paired.get(0)[0].data(), 1e-6f);
    }

    @Test
    void labelEncodingAndClassWeightingAreAvailableFromTensorPackage() {
        GradTensor encoded = TensorDatasets.classLabels(0, 1, 1);
        GradTensor binary = TensorDatasets.binaryLabels(true, false, true);

        assertEquals(3, encoded.data().length);
        assertArrayEquals(new float[] {1f, 0f, 1f}, binary.data(), 1e-6f);
        assertEquals(2, TensorDatasets.classWeights(0, 1, 1).length);
        assertEquals(3, TensorDatasets.classWeightsFor(3, 0, 1, 1).length);
        assertEquals(3, TensorDatasets.classBalancedSampleWeights(0, 1, 1).length);
    }

    @Test
    void tensorDatasetFacadeRejectsNullInputs() {
        assertThrows(NullPointerException.class,
                () -> TensorDatasets.of(null, GradTensor.of(new float[] {1f}, 1)));
        assertThrows(NullPointerException.class,
                () -> TensorDatasets.classification(
                        GradTensor.of(new float[] {1f}, 1), null));
    }
}
