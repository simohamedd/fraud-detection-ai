package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;
import org.junit.jupiter.api.Test;

class BootstrapTest {

    @Test
    void intervalSurroundsTheEstimateOnTheFullData() {
        Sample d = sample(2_000, 0.05, 1);
        Bootstrap.Interval i = Bootstrap.interval(d.scores, d.y, Metrics::averagePrecision, 500, 0.95, 1);
        assertEquals(Metrics.averagePrecision(d.scores, d.y), i.estimate(), 1e-12);
        assertTrue(i.lower() < i.estimate() && i.estimate() < i.upper(), i.toString());
    }

    @Test
    void sameSeedGivesSameInterval() {
        Sample d = sample(1_000, 0.05, 2);
        assertEquals(Bootstrap.interval(d.scores, d.y, Metrics::rocAuc, 200, 0.9, 42),
                Bootstrap.interval(d.scores, d.y, Metrics::rocAuc, 200, 0.9, 42));
    }

    @Test
    void everyResampleKeepsTheClassCounts() {
        Sample d = sample(500, 0.04, 3);
        int fraud = 0;
        for (boolean v : d.y) if (v) fraud++;
        Bootstrap.Metric positives = (s, y) -> {
            int n = 0;
            for (boolean v : y) if (v) n++;
            return n;
        };
        Bootstrap.Interval i = Bootstrap.interval(d.scores, d.y, positives, 100, 0.95, 3);
        assertEquals(fraud, i.lower(), 0);
        assertEquals(fraud, i.upper(), 0);
    }

    @Test
    void perfectSeparationHasNoUncertainty() {
        double[] s = {0.9, 0.8, 0.1, 0.2, 0.3};
        boolean[] y = {true, true, false, false, false};
        Bootstrap.Interval i = Bootstrap.interval(s, y, Metrics::rocAuc, 100, 0.95, 4);
        assertEquals(1, i.lower(), 0);
        assertEquals(1, i.upper(), 0);
    }

    @Test
    void moreDataGivesANarrowerInterval() {
        Sample small = sample(500, 0.05, 5);
        Sample large = sample(20_000, 0.05, 5);
        double narrow = Bootstrap.interval(large.scores, large.y, Metrics::averagePrecision, 200, 0.95, 5).width();
        double wide = Bootstrap.interval(small.scores, small.y, Metrics::averagePrecision, 200, 0.95, 5).width();
        assertTrue(narrow < wide / 2, "narrow " + narrow + " vs wide " + wide);
    }

    @Test
    void higherConfidenceGivesAWiderInterval() {
        Sample d = sample(2_000, 0.05, 6);
        double w80 = Bootstrap.interval(d.scores, d.y, Metrics::averagePrecision, 500, 0.8, 6).width();
        double w99 = Bootstrap.interval(d.scores, d.y, Metrics::averagePrecision, 500, 0.99, 6).width();
        assertTrue(w99 > w80);
    }

    @Test
    void quantileInterpolatesBetweenRanks() {
        double[] sorted = {1, 2, 3, 4, 5};
        assertEquals(1, Bootstrap.quantile(sorted, 0), 1e-12);
        assertEquals(3, Bootstrap.quantile(sorted, 0.5), 1e-12);
        assertEquals(1.4, Bootstrap.quantile(sorted, 0.1), 1e-12);
        assertEquals(5, Bootstrap.quantile(sorted, 1), 1e-12);
    }

    @Test
    void metricCantChangeTheCallersArrays() {
        Sample d = sample(300, 0.1, 7);
        double[] before = d.scores.clone();
        Bootstrap.interval(d.scores, d.y, (s, y) -> { java.util.Arrays.fill(s, 0); return 0; }, 20, 0.95, 7);
        assertTrue(java.util.Arrays.equals(before, d.scores));
    }

    @Test
    void rejectsBadInput() {
        double[] s = {0.9, 0.1};
        boolean[] y = {true, false};
        assertThrows(IllegalArgumentException.class, () -> Bootstrap.interval(s, new boolean[3], Metrics::rocAuc, 100, 0.95, 1));
        assertThrows(IllegalArgumentException.class, () -> Bootstrap.interval(s, new boolean[2], Metrics::rocAuc, 100, 0.95, 1));
        assertThrows(IllegalArgumentException.class, () -> Bootstrap.interval(s, new boolean[] {true, true}, Metrics::rocAuc, 100, 0.95, 1));
        assertThrows(IllegalArgumentException.class, () -> Bootstrap.interval(s, y, Metrics::rocAuc, 5, 0.95, 1));
        assertThrows(IllegalArgumentException.class, () -> Bootstrap.interval(s, y, Metrics::rocAuc, 100, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> Bootstrap.interval(s, y, Metrics::rocAuc, 100, 0, 1));
        assertThrows(IllegalArgumentException.class, () -> Bootstrap.interval(s, y, (a, b) -> Double.NaN, 100, 0.95, 1));
    }

    private record Sample(double[] scores, boolean[] y) { }

    /** Overlapping scores: positives centred higher than negatives, so the metrics are good but not perfect. */
    private static Sample sample(int n, double rate, long seed) {
        Random r = new Random(seed);
        double[] s = new double[n];
        boolean[] y = new boolean[n];
        for (int i = 0; i < n; i++) {
            y[i] = r.nextDouble() < rate;
            s[i] = LogisticRegression.sigmoid((y[i] ? 1.5 : -1.5) + 1.2 * r.nextGaussian());
        }
        return new Sample(s, y);
    }
}
