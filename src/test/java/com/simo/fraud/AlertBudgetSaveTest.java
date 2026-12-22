package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class AlertBudgetSaveTest {

    @Test
    void thresholdAboveEveryScoreSurvivesSaveAndLoad(@TempDir Path dir) throws IOException {
        FraudDetector d = FraudDetector.train(SyntheticData.generate(4_000, 2), 2);
        // A thousand purchases in the last hour saturates the sigmoid at exactly 1.
        Transaction burst = new Transaction(900, 3, 800, 0.9, true, 1_000, true);
        assertEquals(1.0, d.score(burst), 0);

        // Two tied alerts against a budget of one: nothing can be flagged.
        d.calibrateForAlertRate(List.of(burst, burst), 0.5);
        assertTrue(d.threshold() > 1);
        assertFalse(d.isFraud(burst));

        Path file = dir.resolve("model.properties");
        d.save(file);
        FraudDetector loaded = FraudDetector.load(file);
        assertEquals(d.threshold(), loaded.threshold(), 0);
        assertFalse(loaded.isFraud(burst));
    }
}
