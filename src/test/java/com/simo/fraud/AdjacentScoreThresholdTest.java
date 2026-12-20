package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

/**
 * Scores that are neighbouring doubles leave no room for a threshold between them. A saturated
 * sigmoid produces exactly that near 1, so the threshold helpers must still flag only the higher one.
 */
class AdjacentScoreThresholdTest {

    private static final double TOP = 0.9999999999999999;
    private static final double NEXT = Math.nextDown(TOP);

    @Test
    void betweenAlwaysSeparatesTheTwoScores() {
        double[][] pairs = {{TOP, NEXT}, {0.3, Math.nextDown(0.3)}, {0.5, Math.nextDown(0.5)}, {0.8, 0.2}, {1, Math.nextDown(1.0)}};
        for (double[] p : pairs) {
            double t = Metrics.between(p[0], p[1]);
            assertTrue(t > p[1] && t <= p[0], t + " should flag " + p[0] + " but not " + p[1]);
        }
        // With room in between it is still the midpoint.
        assertEquals(0.5, Metrics.between(0.8, 0.2), 0);
    }

    @Test
    void alertBudgetIsKeptForAdjacentScores() {
        double[] scores = {TOP, NEXT};
        double t = Metrics.thresholdForAlertRate(scores, 0.5);
        Metrics.Confusion c = Metrics.confusion(scores, new boolean[] {true, false}, t);
        assertEquals(1, c.truePositives() + c.falsePositives());
    }

    @Test
    void nothingIsFlaggedWhenTheTopScoreIsJustBelowOne() {
        double top = Math.nextDown(1.0);
        double t = Metrics.thresholdForAlertRate(new double[] {top, 0.2}, 0.4);
        assertTrue(t > top, "threshold " + t + " flags the top score");
    }

    @Test
    void recallAndF1ThresholdsDoNotFlagTheNextScore() {
        double[] scores = {TOP, NEXT, 0.1};
        boolean[] y = {true, false, false};
        double recall = Metrics.thresholdForRecall(scores, y, 1.0);
        assertEquals(0, Metrics.confusion(scores, y, recall).falsePositives());
        double f1 = Metrics.bestF1Threshold(scores, y);
        assertEquals(0, Metrics.confusion(scores, y, f1).falsePositives());
    }

    @Test
    void costThresholdDoesNotFlagTheNextScore() {
        double[] scores = {TOP, NEXT, 0.1};
        boolean[] y = {true, false, false};
        double t = Metrics.minCostThreshold(scores, y, new double[] {100, 0, 0}, 5);
        Metrics.Confusion c = Metrics.confusion(scores, y, t);
        assertEquals(1, c.truePositives());
        assertEquals(0, c.falsePositives());
        assertEquals(0, Metrics.cost(scores, y, new double[] {100, 0, 0}, 5, t), 0);
    }
}
