package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

class PrecisionRecallCurveTest {

    @Test
    void walksScoresFromHighestToLowest() {
        double[] scores = {0.9, 0.8, 0.7, 0.1};
        boolean[] y = {true, false, true, false};
        List<Metrics.CurvePoint> curve = Metrics.precisionRecallCurve(scores, y);

        assertEquals(4, curve.size());
        assertPoint(curve.get(0), 0.9, 1, 1.0, 0.5);
        assertPoint(curve.get(1), 0.8, 2, 0.5, 0.5);
        assertPoint(curve.get(2), 0.7, 3, 2.0 / 3, 1.0);
        assertPoint(curve.get(3), 0.1, 4, 0.5, 1.0);
    }

    @Test
    void tiedScoresShareOnePoint() {
        double[] scores = {0.6, 0.6, 0.6, 0.2};
        boolean[] y = {true, false, false, true};
        List<Metrics.CurvePoint> curve = Metrics.precisionRecallCurve(scores, y);

        assertEquals(2, curve.size());
        assertPoint(curve.get(0), 0.6, 3, 1.0 / 3, 0.5);
        assertPoint(curve.get(1), 0.2, 4, 0.5, 1.0);
    }

    @Test
    void agreesWithConfusionAndAveragePrecision() {
        Random r = new Random(11);
        int n = 2_000;
        double[] scores = new double[n];
        boolean[] y = new boolean[n];
        for (int i = 0; i < n; i++) {
            y[i] = r.nextDouble() < 0.05;
            // Round so plenty of scores tie.
            scores[i] = Math.round((y[i] ? 0.3 : 0) + 0.7 * r.nextDouble() * 100) / 100.0;
        }
        List<Metrics.CurvePoint> curve = Metrics.precisionRecallCurve(scores, y);

        double area = 0, previousRecall = 0;
        for (Metrics.CurvePoint p : curve) {
            Metrics.Confusion c = Metrics.confusion(scores, y, p.threshold());
            assertEquals(c.truePositives() + c.falsePositives(), p.flagged());
            assertEquals(c.precision(), p.precision(), 1e-12);
            assertEquals(c.recall(), p.recall(), 1e-12);
            assertTrue(p.recall() >= previousRecall);
            area += (p.recall() - previousRecall) * p.precision();
            previousRecall = p.recall();
        }
        assertEquals(1.0, curve.get(curve.size() - 1).recall(), 1e-12);
        assertEquals(n, curve.get(curve.size() - 1).flagged());
        assertEquals(Metrics.averagePrecision(scores, y), area, 1e-12);
    }

    @Test
    void rejectsInputsItCannotMeasure() {
        assertThrows(IllegalArgumentException.class,
                () -> Metrics.precisionRecallCurve(new double[] {0.2, 0.4}, new boolean[] {false, false}));
        assertThrows(IllegalArgumentException.class,
                () -> Metrics.precisionRecallCurve(new double[] {0.2}, new boolean[] {true, false}));
        assertThrows(IllegalArgumentException.class,
                () -> Metrics.precisionRecallCurve(new double[] {Double.NaN, 0.4}, new boolean[] {true, false}));
        assertThrows(IllegalArgumentException.class,
                () -> Metrics.precisionRecallCurve(new double[0], new boolean[0]));
    }

    private static void assertPoint(Metrics.CurvePoint p, double threshold, int flagged, double precision, double recall) {
        assertEquals(threshold, p.threshold(), 1e-12);
        assertEquals(flagged, p.flagged());
        assertEquals(precision, p.precision(), 1e-12);
        assertEquals(recall, p.recall(), 1e-12);
    }
}
