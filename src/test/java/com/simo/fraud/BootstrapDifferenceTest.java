package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;
import org.junit.jupiter.api.Test;

class BootstrapDifferenceTest {

    @Test
    void pairedIntervalSeesARealGapThatSeparateIntervalsHide() {
        Pair p = pair(3_000, 0.15, 1);
        Bootstrap.Interval a = Bootstrap.interval(p.a, p.y, Metrics::averagePrecision, 500, 0.95, 1);
        Bootstrap.Interval b = Bootstrap.interval(p.b, p.y, Metrics::averagePrecision, 500, 0.95, 1);
        // On their own the two intervals overlap, so they look indistinguishable...
        assertTrue(a.lower() < b.upper(), a + " vs " + b);
        // ...but scored on the same resamples, A wins every time.
        Bootstrap.Interval d = Bootstrap.difference(p.a, p.b, p.y, Metrics::averagePrecision, 500, 0.95, 1);
        assertEquals(a.estimate() - b.estimate(), d.estimate(), 1e-12);
        assertTrue(d.lower() > 0, d.toString());
        assertFalse(d.contains(0));
        assertTrue(d.width() < a.width() / 2, "paired " + d.width() + " vs separate " + a.width());
    }

    @Test
    void swappingTheModelsFlipsTheSign() {
        Pair p = pair(2_000, 0.3, 2);
        Bootstrap.Interval ab = Bootstrap.difference(p.a, p.b, p.y, Metrics::rocAuc, 200, 0.9, 2);
        Bootstrap.Interval ba = Bootstrap.difference(p.b, p.a, p.y, Metrics::rocAuc, 200, 0.9, 2);
        assertEquals(-ab.estimate(), ba.estimate(), 1e-12);
        assertEquals(-ab.upper(), ba.lower(), 1e-12);
        assertEquals(-ab.lower(), ba.upper(), 1e-12);
    }

    @Test
    void aModelComparedWithItselfDiffersByExactlyZero() {
        Pair p = pair(1_000, 0.2, 3);
        Bootstrap.Interval d = Bootstrap.difference(p.a, p.a, p.y, Metrics::averagePrecision, 100, 0.95, 3);
        assertEquals(0, d.estimate(), 0);
        assertEquals(0, d.lower(), 0);
        assertEquals(0, d.upper(), 0);
        assertTrue(d.contains(0));
    }

    @Test
    void sameSeedGivesSameInterval() {
        Pair p = pair(1_000, 0.2, 4);
        assertEquals(Bootstrap.difference(p.a, p.b, p.y, Metrics::rocAuc, 100, 0.95, 42),
                Bootstrap.difference(p.a, p.b, p.y, Metrics::rocAuc, 100, 0.95, 42));
    }

    @Test
    void rejectsBadInput() {
        double[] s = {0.9, 0.1};
        boolean[] y = {true, false};
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> Bootstrap.difference(s, new double[3], y, Metrics::rocAuc, 100, 0.95, 1));
        assertTrue(e.getMessage().contains("2 and 3 scores but 2 labels"), e.getMessage());
        assertThrows(IllegalArgumentException.class, () -> Bootstrap.difference(s, s, new boolean[3], Metrics::rocAuc, 100, 0.95, 1));
        assertThrows(IllegalArgumentException.class, () -> Bootstrap.difference(s, s, new boolean[2], Metrics::rocAuc, 100, 0.95, 1));
        assertThrows(IllegalArgumentException.class, () -> Bootstrap.difference(s, s, y, Metrics::rocAuc, 5, 0.95, 1));
        assertThrows(IllegalArgumentException.class, () -> Bootstrap.difference(s, s, y, Metrics::rocAuc, 100, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> Bootstrap.difference(s, s, y, (a, b) -> Double.NaN, 100, 0.95, 1));
    }

    private record Pair(double[] a, double[] b, boolean[] y) { }

    /**
     * Two models built on the same underlying signal, so their mistakes are strongly correlated,
     * with model A pushing fraud a little higher by {@code edge} log-odds.
     */
    private static Pair pair(int n, double edge, long seed) {
        Random r = new Random(seed);
        double[] a = new double[n], b = new double[n];
        boolean[] y = new boolean[n];
        for (int i = 0; i < n; i++) {
            y[i] = r.nextDouble() < 0.05;
            double base = (y[i] ? 1.5 : -1.5) + 1.2 * r.nextGaussian();
            a[i] = LogisticRegression.sigmoid(base + (y[i] ? edge : 0) + 0.2 * r.nextGaussian());
            b[i] = LogisticRegression.sigmoid(base + 0.2 * r.nextGaussian());
        }
        return new Pair(a, b, y);
    }
}
