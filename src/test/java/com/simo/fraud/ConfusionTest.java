package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class ConfusionTest {

    @Test
    void countsEachOutcomeWithTheThresholdInclusive() {
        double[] scores = {0.9, 0.5, 0.49, 0.1, 0.7};
        boolean[] y = {true, false, true, false, true};
        Metrics.Confusion c = Metrics.confusion(scores, y, 0.5);
        assertEquals(2, c.truePositives());
        assertEquals(1, c.falsePositives());
        assertEquals(1, c.falseNegatives());
        assertEquals(1, c.trueNegatives());
    }

    @Test
    void rejectsScoresAndLabelsOfDifferentLengths() {
        // Extra scores used to be ignored, and too few crashed with an index error.
        IllegalArgumentException longer = assertThrows(IllegalArgumentException.class,
                () -> Metrics.confusion(new double[] {0.9, 0.1, 0.8}, new boolean[] {true, false}, 0.5));
        assertTrue(longer.getMessage().contains("3 scores but 2 labels"), longer.getMessage());
        assertThrows(IllegalArgumentException.class,
                () -> Metrics.confusion(new double[] {0.9}, new boolean[] {true, false}, 0.5));
    }

    @Test
    void rejectsNaNScoresInsteadOfCountingThemAsPassed() {
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> Metrics.confusion(new double[] {0.9, Double.NaN}, new boolean[] {true, true}, 0.5));
        assertTrue(e.getMessage().contains("score 1"), e.getMessage());
    }

    @Test
    void rejectsNaNThreshold() {
        assertThrows(IllegalArgumentException.class,
                () -> Metrics.confusion(new double[] {0.9, 0.1}, new boolean[] {true, false}, Double.NaN));
    }

    @Test
    void emptyInputGivesAnEmptyMatrix() {
        Metrics.Confusion c = Metrics.confusion(new double[0], new boolean[0], 0.5);
        assertEquals(0, c.truePositives() + c.falsePositives() + c.trueNegatives() + c.falseNegatives());
        assertEquals(0, c.mcc());
    }
}
