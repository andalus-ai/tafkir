package tech.kayys.tafkir.train.data;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;
import tech.kayys.tafkir.ml.autograd.GradTensor;
import tech.kayys.tafkir.train.data.tensor.TensorDatasetSplits;

class TensorDatasetSplitsTest {
    private static GradTensor inputs() {
        return GradTensor.of(new float[] {
            1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f, 10f
        }, 5, 2);
    }

    private static GradTensor labels() {
        return GradTensor.of(new float[] {0f, 1f, 0f, 1f, 0f}, 5);
    }

    @Test
    void randomSplitFacadePreservesAllSamples() {
        var split = TensorDatasetSplits.random(inputs(), labels(), 0.8, 42L);

        assertEquals(5, split.train().size() + split.validation().size());
    }

    @Test
    void kFoldFacadeProducesRequestedNumberOfFolds() {
        var folds = TensorDatasetSplits.kFold(inputs(), labels(), 5, 42L);

        assertEquals(5, folds.size());
        assertEquals(5, folds.getFirst().train().size() + folds.getFirst().validation().size());
    }
}
