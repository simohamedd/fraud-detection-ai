package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

class ScoreDriftTest {

    @Test
    void identicalScoresHaveNoDrift() {
        double[] s = uniform(1_000, 1);
        assertEquals(0, Metrics.populationStabilityIndex(s, s.clone(), 10), 1e-12);
    }

    @Test
    void matchesTheFormulaOnHandWorkedGroups() {
        // Reference cut into quartiles at 2, 3 and 4; actual puts half its scores in the first group.
        double[] reference = {1, 2, 3, 4};
        double[] actual = {0.5, 1.5, 2.5, 4.5};
        double[] r = {0.25, 0.25, 0.25, 0.25};
        double[] a = {0.5, 0.25, 0, 0.25};
        double expected = 0;
        for (int g = 0; g < 4; g++) {
            double ag = Math.max(a[g], 1e-4);
            expected += (ag - r[g]) * Math.log(ag / r[g]);
        }
        assertEquals(expected, Metrics.populationStabilityIndex(reference, actual, 4), 1e-12);
    }

    @Test
    void sameDistributionStaysStableAndAShiftDoesNot() {
        double[] reference = uniform(5_000, 2);
        double[] sameSource = uniform(5_000, 3);
        double[] shifted = uniform(5_000, 4);
        for (int i = 0; i < shifted.length; i++) shifted[i] = Math.min(1, shifted[i] + 0.3);
        assertTrue(Metrics.populationStabilityIndex(reference, sameSource, 10) < 0.1);
        assertTrue(Metrics.populationStabilityIndex(reference, shifted, 10) > 0.25);
    }

    @Test
    void emptyGroupsStayFinite() {
        double[] reference = uniform(1_000, 5);
        double[] allHigh = new double[200];
        java.util.Arrays.fill(allHigh, 0.999);
        double psi = Metrics.populationStabilityIndex(reference, allHigh, 10);
        assertTrue(Double.isFinite(psi) && psi > 1, "psi was " + psi);
    }

    @Test
    void tiedReferenceScoresUseFewerGroups() {
        // Mostly zero, as with a model that's sure most purchases are fine: only one usable cut point.
        double[] reference = new double[100];
        for (int i = 90; i < 100; i++) reference[i] = 0.8;
        double[] same = reference.clone();
        assertEquals(0, Metrics.populationStabilityIndex(reference, same, 10), 1e-12);
        double[] moreRisky = new double[100];
        for (int i = 50; i < 100; i++) moreRisky[i] = 0.8;
        assertTrue(Metrics.populationStabilityIndex(reference, moreRisky, 10) > 0.25);
    }

    @Test
    void detectorScoresDriftWhenAmountsChange() {
        List<Transaction> all = SyntheticData.generate(12_000, 9);
        FraudDetector d = FraudDetector.train(all.subList(0, 6_000), 9);
        double[] reference = d.scores(all.subList(6_000, 9_000));
        List<Transaction> recent = all.subList(9_000, 12_000);
        List<Transaction> bigger = recent.stream()
                .map(t -> new Transaction(t.amount() * 3, t.hourOfDay(), t.distanceFromHomeKm(), t.merchantRisk(),
                        t.online(), t.txLastHour(), t.fraud()))
                .toList();
        assertTrue(Metrics.populationStabilityIndex(reference, d.scores(recent), 10) < 0.1);
        assertTrue(Metrics.populationStabilityIndex(reference, d.scores(bigger), 10) > 0.25);
    }

    @Test
    void rejectsBadInput() {
        double[] ok = {0.1, 0.2};
        assertThrows(IllegalArgumentException.class, () -> Metrics.populationStabilityIndex(ok, ok, 1));
        assertThrows(IllegalArgumentException.class, () -> Metrics.populationStabilityIndex(new double[0], ok, 10));
        assertThrows(IllegalArgumentException.class, () -> Metrics.populationStabilityIndex(ok, new double[0], 10));
        assertThrows(IllegalArgumentException.class, () -> Metrics.populationStabilityIndex(new double[] {Double.NaN}, ok, 10));
        assertThrows(IllegalArgumentException.class, () -> Metrics.populationStabilityIndex(ok, new double[] {0.3, Double.NaN}, 10));
    }

    private static double[] uniform(int n, long seed) {
        Random r = new Random(seed);
        double[] out = new double[n];
        for (int i = 0; i < n; i++) out[i] = r.nextDouble();
        return out;
    }
}
