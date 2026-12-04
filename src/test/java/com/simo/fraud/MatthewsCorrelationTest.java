package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.Test;

class MatthewsCorrelationTest {

    @Test
    void matchesTheFormulaOnAKnownMatrix() {
        Metrics.Confusion c = new Metrics.Confusion(6, 2, 90, 2);
        double expected = (6.0 * 90 - 2.0 * 2) / Math.sqrt(8.0 * 8 * 92 * 92);
        assertEquals(expected, c.mcc(), 1e-12);
    }

    @Test
    void perfectInvertedAndChanceFlags() {
        assertEquals(1, new Metrics.Confusion(3, 0, 97, 0).mcc(), 1e-12);
        assertEquals(-1, new Metrics.Confusion(0, 97, 0, 3).mcc(), 1e-12);
        // Flagging at the same rate in both classes carries no information.
        assertEquals(0, new Metrics.Confusion(1, 10, 90, 9).mcc(), 1e-12);
    }

    @Test
    void approvingEverythingScoresZeroDespiteHighAccuracy() {
        double[] scores = new double[100];
        boolean[] y = new boolean[100];
        for (int i = 0; i < 3; i++) y[i] = true;
        Metrics.Confusion c = Metrics.confusion(scores, y, 0.5);
        assertEquals(0.97, c.accuracy(), 1e-12);
        assertEquals(0, c.mcc(), 1e-12);
        assertEquals(0, Metrics.confusion(scores, y, 0.0).mcc(), 1e-12, "flagging everything is undefined too");
        assertEquals(0, new Metrics.Confusion(0, 0, 0, 0).mcc(), 1e-12);
    }

    @Test
    void doesNotOverflowOnLargeCounts() {
        Metrics.Confusion c = new Metrics.Confusion(2_000_000, 1_000_000, 900_000_000, 500_000);
        assertTrue(c.mcc() > 0 && c.mcc() < 1, "mcc was " + c.mcc());
    }

    @Test
    void trainedModelIsWellAboveChance() {
        List<Transaction> all = SyntheticData.generate(15_000, 4);
        FraudDetector d = FraudDetector.train(all.subList(0, 9_000), 4);
        d.calibrate(all.subList(9_000, 12_000));
        List<Transaction> test = all.subList(12_000, 15_000);
        Metrics.Confusion c = Metrics.confusion(d.scores(test), FraudDetector.labels(test), d.threshold());
        assertTrue(c.mcc() > 0.5, "mcc was " + c.mcc());
    }
}
