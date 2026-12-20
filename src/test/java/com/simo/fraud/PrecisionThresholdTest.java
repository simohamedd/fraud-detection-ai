package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

class PrecisionThresholdTest {

    @Test
    void picksTheLowestThresholdThatMeetsTheTarget() {
        // Flagging the top four gives 3 of 4 fraud (75%); the top five 3 of 5 (60%).
        double[] scores = {0.95, 0.9, 0.8, 0.7, 0.6, 0.4};
        boolean[] y = {true, true, false, true, false, false};
        double t = Metrics.thresholdForPrecision(scores, y, 0.75);
        assertEquals(0.65, t, 1e-12);
        Metrics.Confusion c = Metrics.confusion(scores, y, t);
        assertEquals(3, c.truePositives());
        assertEquals(1, c.falsePositives());
    }

    @Test
    void looksPastADipInPrecision() {
        // Precision goes 100%, 50%, then back to 75% once the two lower frauds are flagged.
        double[] scores = {0.9, 0.8, 0.7, 0.6, 0.2};
        boolean[] y = {true, false, true, true, false};
        double t = Metrics.thresholdForPrecision(scores, y, 0.75);
        assertEquals(0.4, t, 1e-12);
        assertEquals(1.0, Metrics.confusion(scores, y, t).recall(), 0);
    }

    @Test
    void tiedScoresAreFlaggedTogether() {
        // The three tied at 0.5 hold one fraud: flagging them drops precision to 50%.
        double[] scores = {0.9, 0.5, 0.5, 0.5, 0.1};
        boolean[] y = {true, false, true, false, false};
        assertEquals(0.7, Metrics.thresholdForPrecision(scores, y, 0.6), 1e-12);
        assertEquals(0.3, Metrics.thresholdForPrecision(scores, y, 0.5), 1e-12);
    }

    @Test
    void lowestScoreIsReturnedWhenEverythingMeetsTheTarget() {
        assertEquals(0.2, Metrics.thresholdForPrecision(new double[] {0.8, 0.2}, new boolean[] {true, true}, 1.0), 0);
    }

    @Test
    void targetIsCountedExactlyDespiteRounding() {
        // 0.7 * 10 is 7.000000000000001 in floating point; 7 fraud among 10 alerts must be enough.
        double[] scores = new double[11];
        boolean[] y = new boolean[11];
        for (int i = 0; i < 11; i++) { scores[i] = 1 - i / 100.0; y[i] = i < 7; }
        double t = Metrics.thresholdForPrecision(scores, y, 0.7);
        Metrics.Confusion c = Metrics.confusion(scores, y, t);
        assertEquals(7, c.truePositives());
        assertEquals(3, c.falsePositives());
    }

    @Test
    void alwaysMeetsTheTargetAndNoLowerThresholdDoes() {
        Random r = new Random(23);
        for (int run = 0; run < 50; run++) {
            int n = 300;
            double[] scores = new double[n];
            boolean[] y = new boolean[n];
            for (int i = 0; i < n; i++) {
                y[i] = r.nextDouble() < 0.1;
                scores[i] = Math.round(((y[i] ? 0.7 : 0.3) + r.nextGaussian() * 0.15) * 100) / 100.0;
            }
            scores[0] = 2;
            y[0] = true;
            double target = 0.3 + 0.7 * r.nextDouble();
            double t = Metrics.thresholdForPrecision(scores, y, target);
            assertTrue(Metrics.confusion(scores, y, t).precision() >= target - 1e-12);
            for (double s : scores) {
                if (s < t) {
                    assertTrue(Metrics.confusion(scores, y, s).precision() < target,
                            "threshold " + s + " is lower and also meets " + target);
                }
            }
        }
    }

    @Test
    void unreachableTargetSaysWhatCanBeReached() {
        double[] scores = {0.9, 0.8, 0.7};
        boolean[] y = {false, true, false};
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> Metrics.thresholdForPrecision(scores, y, 0.6));
        assertTrue(e.getMessage().contains("0.5"), e.getMessage());
    }

    @Test
    void detectorCalibratesToAPrecisionTarget() {
        List<Transaction> all = SyntheticData.generate(12_000, 9);
        FraudDetector d = FraudDetector.train(all.subList(0, 8_000), 9);
        List<Transaction> validation = all.subList(8_000, 12_000);
        d.calibrateForPrecision(validation, 0.8);
        Metrics.Confusion c = Metrics.confusion(d.scores(validation), FraudDetector.labels(validation), d.threshold());
        assertTrue(c.precision() >= 0.8, "precision " + c.precision());
        // A stricter target is met too.
        d.calibrateForPrecision(validation, 0.95);
        assertTrue(Metrics.confusion(d.scores(validation), FraudDetector.labels(validation), d.threshold()).precision() >= 0.95);
    }

    @Test
    void rejectsBadInputAndKeepsTheThreshold() {
        double[] s = {0.2, 0.8};
        boolean[] y = {false, true};
        assertThrows(IllegalArgumentException.class, () -> Metrics.thresholdForPrecision(s, y, 0));
        assertThrows(IllegalArgumentException.class, () -> Metrics.thresholdForPrecision(s, y, 1.1));
        assertThrows(IllegalArgumentException.class, () -> Metrics.thresholdForPrecision(s, y, Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> Metrics.thresholdForPrecision(s, new boolean[] {true}, 0.5));
        assertThrows(IllegalArgumentException.class,
                () -> Metrics.thresholdForPrecision(new double[] {Double.NaN, 0.3}, y, 0.5));
        assertThrows(IllegalArgumentException.class,
                () -> Metrics.thresholdForPrecision(s, new boolean[] {false, false}, 0.5));

        List<Transaction> all = SyntheticData.generate(6_000, 2);
        FraudDetector d = FraudDetector.train(all.subList(0, 4_000), 2);
        double before = d.threshold();
        List<Transaction> genuineOnly = all.subList(4_000, 6_000).stream().filter(t -> !t.fraud()).toList();
        assertThrows(IllegalArgumentException.class, () -> d.calibrateForPrecision(genuineOnly, 0.8));
        assertThrows(IllegalArgumentException.class, () -> d.calibrateForPrecision(all.subList(4_000, 6_000), 2));
        assertEquals(before, d.threshold(), 0);
    }
}
