package tech.kayys.tafkir.train.data;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;
import org.junit.jupiter.api.Test;
import tech.kayys.tafkir.ml.autograd.GradTensor;
import tech.kayys.tafkir.train.data.tensor.TensorSample;

class TensorSampleTest {
    @Test
    void legacySampleConvertsToDedicatedTensorSampleAndBack() {
        Dataset.Sample legacy = new Dataset.Sample(
                GradTensor.of(new float[] {1f, 2f}, 2),
                GradTensor.of(new float[] {3f}, 1));

        TensorSample tensorSample = legacy.toTensorSample();
        Dataset.Sample roundTrip = Dataset.Sample.from(tensorSample);

        assertArrayEquals(new float[] {1f, 2f}, tensorSample.input().data(), 1e-6f);
        assertArrayEquals(new float[] {3f}, roundTrip.label().data(), 1e-6f);
    }

    @Test
    void dedicatedTensorSampleRejectsNullTensors() {
        GradTensor value = GradTensor.of(new float[] {1f}, 1);
        assertThrows(NullPointerException.class, () -> new TensorSample(null, value));
        assertThrows(NullPointerException.class, () -> new TensorSample(value, null));
    }

    @Test
    void tensorPackageFacadeBuildsAndCollatesLoaders() {
        var dataset = new DataLoader.TensorDatasetAdapter() {
            @Override
            public int size() {
                return 2;
            }

            @Override
            public GradTensor[] get(int index) {
                return switch (index) {
                    case 0 -> new GradTensor[] {
                        GradTensor.of(new float[] {1f, 2f}, 2),
                        GradTensor.of(new float[] {0f}, 1)
                    };
                    case 1 -> new GradTensor[] {
                        GradTensor.of(new float[] {3f, 4f}, 2),
                        GradTensor.of(new float[] {1f}, 1)
                    };
                    default -> throw new IndexOutOfBoundsException(index);
                };
            }
        };

        var loader = tech.kayys.tafkir.train.data.tensor.TensorDataLoaders.builder(dataset)
                .batchSize(2)
                .build();
        var batch = loader.iterator().next();

        assertArrayEquals(new float[] {1f, 2f, 3f, 4f}, batch.inputs().data(), 1e-6f);
        assertArrayEquals(new float[] {0f, 1f}, batch.labels().data(), 1e-6f);
    }

    @Test
    void dedicatedTensorSamplesUsePublicDataLoaderCollator() {
        var collator = tech.kayys.tafkir.train.data.tensor.TensorDataLoaders.batchCollate();
        DataLoader.Batch batch = collator.apply(List.of(
                new TensorSample(GradTensor.of(new float[] {1f, 2f}, 2), GradTensor.of(new float[] {0f}, 1)),
                new TensorSample(GradTensor.of(new float[] {3f, 4f}, 2), GradTensor.of(new float[] {1f}, 1))));

        assertArrayEquals(new float[] {1f, 2f, 3f, 4f}, batch.inputs().data(), 1e-6f);
        assertArrayEquals(new float[] {0f, 1f}, batch.labels().data(), 1e-6f);
        assertEquals(2, batch.inputs().shape()[0]);
    }
    @Test
    void tensorPackageBatchContractsAdaptToLegacyBatchTypes() {
        var samples = List.of(
                new TensorSample(GradTensor.of(new float[] {1f, 2f}, 2), GradTensor.of(new float[] {0f}, 1)),
                new TensorSample(GradTensor.of(new float[] {3f, 4f}, 2), GradTensor.of(new float[] {1f}, 1)));

        var batch = tech.kayys.tafkir.train.data.tensor.TensorDataLoaders
                .tensorBatchCollate().apply(samples);
        DataLoader.Batch legacy = batch.toLegacyBatch();

        assertArrayEquals(new float[] {1f, 2f, 3f, 4f}, batch.inputs().data(), 1e-6f);
        assertArrayEquals(new float[] {0f, 1f}, legacy.labels().data(), 1e-6f);
        assertEquals(2, batch.inputs().shape()[0]);
    }

    @Test
    void paddedTensorBatchUsesExistingPaddingValidationAndDefensiveLengths() {
        var samples = List.of(
                new Dataset.Sample(
                        GradTensor.of(new float[] {1f, 2f}, 2),
                        GradTensor.of(new float[] {0f, 1f}, 2)),
                new Dataset.Sample(
                        GradTensor.of(new float[] {3f}, 1),
                        GradTensor.of(new float[] {1f}, 1)));

        var padded = tech.kayys.tafkir.train.data.tensor.TensorDataLoaders
                .paddedBatchCollate(0f, -100f).apply(samples);
        int[] lengths = padded.inputLengths();
        lengths[0] = 99;

        assertArrayEquals(new int[] {2, 1}, padded.inputLengths());
        assertArrayEquals(new float[] {1f, 2f, 3f, 0f}, padded.inputs().data(), 1e-6f);
        assertArrayEquals(new float[] {0f, 1f, 1f, -100f}, padded.labels().data(), 1e-6f);
        assertEquals(2, padded.batch().inputs().shape()[0]);
    }


    @Test
    void tensorBatchValidatesWithoutConstructingLegacyBatch() {
        var inputs = GradTensor.of(new float[] {1f, 2f}, 2);
        var labels = GradTensor.of(new float[] {0f, 1f}, 2);

        var batch = new tech.kayys.tafkir.train.data.tensor.TensorBatch(inputs, labels);

        assertEquals(2, batch.inputs().shape()[0]);
        assertThrows(IllegalArgumentException.class,
                () -> new tech.kayys.tafkir.train.data.tensor.TensorBatch(
                        inputs, GradTensor.of(new float[] {0f}, 1)));
    }

    @Test
    void paddedTensorBatchValidatesAndCopiesItsOwnContract() {
        var inputs = GradTensor.of(new float[] {1f, 2f, 3f, 0f}, 2, 2);
        var labels = GradTensor.of(new float[] {0f, 1f, 1f, -100f}, 2, 2);
        var inputMask = GradTensor.of(new float[] {1f, 1f, 1f, 0f}, 2, 2);
        var labelMask = GradTensor.of(new float[] {1f, 1f, 1f, 0f}, 2, 2);

        var batch = new tech.kayys.tafkir.train.data.tensor.PaddedTensorBatch(
                inputs, labels, inputMask, labelMask, new int[] {2, 1}, new int[] {2, 1});
        int[] exposed = batch.inputLengths();
        exposed[0] = 99;

        assertArrayEquals(new int[] {2, 1}, batch.inputLengths());
        assertThrows(IllegalArgumentException.class,
                () -> new tech.kayys.tafkir.train.data.tensor.PaddedTensorBatch(
                        inputs, labels, inputMask, labelMask, new int[] {3, 1}, new int[] {2, 1}));
    }
}
