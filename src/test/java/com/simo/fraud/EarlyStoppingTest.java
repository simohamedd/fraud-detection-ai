package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;

class EarlyStoppingTest {

    private static final List<Transaction> ALL = SyntheticData.generate(16_000, 5);
    private static final List<Transaction> TRAIN = ALL.subList(0, 10_000);
    private static final List<Transaction> VALIDATION = ALL.subList(10_000, 16_000);

    @Test
    void stopsOncePatienceRunsOutAndKeepsTheBestEpoch() {
        FraudDetector d = FraudDetector.train(TRAIN, VALIDATION, 5);
        double[] v = d.validationLoss();
        assertTrue(v.length < FraudDetector.MAX_EPOCHS, "ran all " + v.length + " epochs");
        assertEquals(v.length, d.trainingLoss().length);
        int best = 0;
        for (int i = 1; i < v.length; i++) if (v[i] < v[best]) best = i;
        assertEquals(best + 1, d.bestEpoch());
        assertEquals(FraudDetector.PATIENCE, v.length - d.bestEpoch());
    }

    @Test
    void keptWeightsAreTheOnesWithTheBestValidationLoss() {
        // The validation loss is measured on the probabilities the detector reports, so scoring
        // the validation set again must reproduce the best value exactly.
        FraudDetector d = FraudDetector.train(TRAIN, VALIDATION, 5);
        double reported = d.validationLoss()[d.bestEpoch() - 1];
        assertEquals(reported, Metrics.logLoss(d.scores(VALIDATION), FraudDetector.labels(VALIDATION)), 1e-9);
    }

    @Test
    void ranksAsWellAsTheFixedEpochModel() {
        List<Transaction> test = SyntheticData.generate(6_000, 6);
        boolean[] y = FraudDetector.labels(test);
        double fixed = Metrics.averagePrecision(FraudDetector.train(TRAIN, 5).scores(test), y);
        double early = Metrics.averagePrecision(FraudDetector.train(TRAIN, VALIDATION, 5).scores(test), y);
        assertTrue(early > fixed - 0.01, "early stopping AP " + early + " vs fixed " + fixed);
    }

    @Test
    void runsToTheLimitWhileTheHeldOutLossKeepsFalling() {
        // A tiny learning rate on cleanly separable data improves a little every epoch.
        int n = 200;
        double[][] x = new double[n][1];
        boolean[] y = new boolean[n];
        for (int i = 0; i < n; i++) {
            y[i] = i % 2 == 0;
            x[i][0] = y[i] ? 1 : -1;
        }
        LogisticRegression m = new LogisticRegression(0.001, 0, 30, 1).fit(x, y, 1, x, y, 3);
        assertEquals(30, m.validationLossHistory().length);
        assertEquals(30, m.bestEpoch());
    }

    @Test
    void plainTrainingHasNoValidationHistory() throws Exception {
        FraudDetector d = FraudDetector.train(TRAIN, 5);
        assertEquals(0, d.validationLoss().length);
        assertEquals(40, d.bestEpoch());
        Path file = Files.createTempFile("model", ".properties");
        try {
            FraudDetector.train(TRAIN, VALIDATION, 5).save(file);
            FraudDetector loaded = FraudDetector.load(file);
            assertEquals(0, loaded.validationLoss().length);
            assertEquals(0, loaded.bestEpoch());
        } finally {
            Files.deleteIfExists(file);
        }
    }

    @Test
    void rejectsUnusableHeldOutData() {
        double[][] x = {{0}, {1}};
        boolean[] y = {false, true};
        LogisticRegression m = new LogisticRegression(0.1, 0, 5, 1);
        assertThrows(IllegalArgumentException.class, () -> m.fit(x, y, 1, x, y, 0));
        assertThrows(IllegalArgumentException.class, () -> m.fit(x, y, 1, new double[][] {{0, 1}}, new boolean[] {true}, 2));
        assertThrows(IllegalArgumentException.class, () -> m.fit(x, y, 1, x, new boolean[] {true}, 2));
        assertThrows(IllegalArgumentException.class, () -> m.fit(x, y, 1, new double[][] {{Double.NaN}}, new boolean[] {true}, 2));
        List<Transaction> genuineOnly = VALIDATION.stream().filter(t -> !t.fraud()).toList();
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> FraudDetector.train(TRAIN, genuineOnly, 5));
        assertTrue(e.getMessage().startsWith("Validation data"), e.getMessage());
    }

    @Test
    void untrainedDetectorHasNothingToReport() {
        assertThrows(IllegalStateException.class, () -> new FraudDetector().validationLoss());
        assertThrows(IllegalStateException.class, () -> new FraudDetector().bestEpoch());
    }
}
