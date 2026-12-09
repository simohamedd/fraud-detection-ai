package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

class TrainingLossTest {

    @Test
    void lossIsRecordedOncePerEpochAndLevelsOff() {
        FraudDetector d = FraudDetector.train(SyntheticData.generate(10_000, 11), 11);
        double[] loss = d.trainingLoss();
        assertEquals(40, loss.length);
        for (double v : loss) assertTrue(Double.isFinite(v) && v > 0, "loss " + v);
        int last = loss.length - 1;
        assertTrue(loss[last] < loss[0], "loss went from " + loss[0] + " to " + loss[last]);
        // Most of the progress happens early; the last few epochs barely move it.
        assertTrue(loss[0] - loss[last] > 20 * Math.abs(loss[last] - loss[last - 5]),
                "first " + loss[0] + ", last " + loss[last] + ", five before " + loss[last - 5]);
    }

    @Test
    void lossMatchesTheWeightedLogLossWithoutRegularisation() {
        // No signal and no L2: the objective is the class-weighted log loss of the predicted
        // probability, which with 9x weighting on 10% positives settles at ln 2 (a 50/50 guess on
        // the balanced problem) before the bias correction.
        int n = 1_000;
        double[][] x = new double[n][1];
        boolean[] y = new boolean[n];
        for (int i = 0; i < n; i += 10) y[i] = true;
        LogisticRegression m = new LogisticRegression(0.1, 0, 300, LogisticRegression.balancedWeight(y)).fit(x, y, 1);
        double[] loss = m.lossHistory();
        assertEquals(300, loss.length);
        assertEquals(Math.log(2), loss[loss.length - 1], 1e-3);
    }

    @Test
    void historyIsACopy() {
        FraudDetector d = FraudDetector.train(SyntheticData.generate(3_000, 2), 2);
        double[] loss = d.trainingLoss();
        double first = loss[0];
        loss[0] = -1;
        assertEquals(first, d.trainingLoss()[0]);
    }

    @Test
    void loadedModelHasNoHistory() throws Exception {
        Path file = Files.createTempFile("model", ".properties");
        try {
            FraudDetector.train(SyntheticData.generate(3_000, 4), 4).save(file);
            assertEquals(0, FraudDetector.load(file).trainingLoss().length);
        } finally {
            Files.deleteIfExists(file);
        }
    }

    @Test
    void untrainedDetectorHasNoLossToReport() {
        assertThrows(IllegalStateException.class, () -> new FraudDetector().trainingLoss());
    }
}
