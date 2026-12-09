package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class ModelInputTest {

    private static final double[][] X = {{0, 1}, {1, 0}, {2, 1}, {3, 0}};
    private static final boolean[] Y = {false, false, true, true};

    @Test
    void badHyperparametersAreRejected() {
        assertThrows(IllegalArgumentException.class, () -> new LogisticRegression(0, 0, 10, 1));
        assertThrows(IllegalArgumentException.class, () -> new LogisticRegression(-0.1, 0, 10, 1));
        assertThrows(IllegalArgumentException.class, () -> new LogisticRegression(Double.NaN, 0, 10, 1));
        assertThrows(IllegalArgumentException.class, () -> new LogisticRegression(0.1, -1e-4, 10, 1));
        assertThrows(IllegalArgumentException.class, () -> new LogisticRegression(0.1, Double.POSITIVE_INFINITY, 10, 1));
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () -> new LogisticRegression(0.1, 0, 0, 1));
        assertTrue(e.getMessage().contains("epochs"), e.getMessage());
        assertDoesNotThrow(() -> new LogisticRegression(0.1, 0, 1, 1));
    }

    @Test
    void nanFeatureIsRejectedInsteadOfPoisoningEveryWeight() {
        double[][] x = {{0, 1}, {1, Double.NaN}, {2, 1}, {3, 0}};
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> new LogisticRegression(0.1, 0, 5, 1).fit(x, Y, 1));
        assertTrue(e.getMessage().contains("row 1"), e.getMessage());
        assertThrows(IllegalArgumentException.class, () -> new StandardScaler().fit(x));
    }

    @Test
    void mismatchedShapesGiveClearErrors() {
        LogisticRegression m = new LogisticRegression(0.1, 0, 5, 1);
        assertThrows(IllegalArgumentException.class, () -> m.fit(new double[0][], new boolean[0], 1));
        IllegalArgumentException labels = assertThrows(IllegalArgumentException.class,
                () -> m.fit(X, new boolean[] {true, false}, 1));
        assertTrue(labels.getMessage().contains("4 rows but 2 labels"), labels.getMessage());
        double[][] ragged = {{0, 1}, {1}, {2, 1}, {3, 0}};
        assertThrows(IllegalArgumentException.class, () -> m.fit(ragged, Y, 1));
        assertThrows(IllegalArgumentException.class, () -> new StandardScaler().fit(ragged));
        assertThrows(IllegalArgumentException.class, () -> new StandardScaler().fit(new double[0][]));
    }

    @Test
    void scoringARowOfTheWrongWidthFails() {
        LogisticRegression m = new LogisticRegression(0.1, 0, 5, 1).fit(X, Y, 1);
        assertThrows(IllegalArgumentException.class, () -> m.predictProbability(new double[] {1}));
        assertThrows(IllegalArgumentException.class, () -> m.predictProbability(new double[] {1, 2, 3}));
        double p = m.predictProbability(new double[] {1, 0});
        assertTrue(p > 0 && p < 1);

        StandardScaler s = new StandardScaler().fit(X);
        assertThrows(IllegalArgumentException.class, () -> s.transform(new double[] {1}));
        assertEquals(2, s.transform(new double[] {1, 0}).length);
    }

    @Test
    void trainingOnATransactionWithAnImpossibleAmountFailsLoudly() {
        // A negative amount becomes log1p(-50) = NaN. Before, this trained a model whose every
        // weight was NaN, so every score was NaN and every purchase was approved. Whether the
        // transaction itself or training rejects it, it must not get through.
        List<Transaction> data = new ArrayList<>(SyntheticData.generate(2_000, 3));
        assertThrows(IllegalArgumentException.class, () -> {
            data.set(10, new Transaction(-50, 12, 2, 0.2, false, 0, false));
            FraudDetector.train(data, 3);
        });
    }

    @Test
    void savedModelsStillLoad() throws Exception {
        java.nio.file.Path file = java.nio.file.Files.createTempFile("model", ".properties");
        try {
            FraudDetector d = FraudDetector.train(SyntheticData.generate(2_000, 5), 5);
            d.save(file);
            FraudDetector loaded = FraudDetector.load(file);
            Transaction t = new Transaction(40, 14, 3, 0.2, false, 0, false);
            assertEquals(d.score(t), loaded.score(t), 1e-12);
        } finally {
            java.nio.file.Files.deleteIfExists(file);
        }
    }
}
