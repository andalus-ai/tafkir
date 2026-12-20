package tech.kayys.tafkir.train.data.tensor;

import org.junit.jupiter.api.Test;
import tech.kayys.tafkir.train.data.DataLoader;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class TensorDataDiagnosticsTest {
    @Test
    void classificationDiagnosticsRejectEmptyBatches() {
        assertThrows(IllegalArgumentException.class,
                () -> TensorDataDiagnostics.classification(List.<DataLoader.Batch>of()));
        assertThrows(IllegalArgumentException.class,
                () -> TensorDataDiagnostics.classification(List.<DataLoader.Batch>of(), 3));
        assertThrows(NullPointerException.class,
                () -> TensorDataDiagnostics.classification((Iterable<DataLoader.Batch>) null));
    }

    @Test
    void multiLabelDiagnosticsRejectEmptyBatches() {
        assertThrows(IllegalArgumentException.class,
                () -> TensorDataDiagnostics.multiLabel(List.<DataLoader.Batch>of()));
        assertThrows(IllegalArgumentException.class,
                () -> TensorDataDiagnostics.multiLabel(List.<DataLoader.Batch>of(), 2));
    }

    @Test
    void paddingDiagnosticsRejectEmptyBatches() {
        assertThrows(IllegalArgumentException.class,
                () -> TensorDataDiagnostics.paddingEfficiency(List.<DataLoader.PaddedBatch>of()));
    }
}
