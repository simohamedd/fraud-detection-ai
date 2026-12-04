package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class ExplanationTest {

    private static final List<Transaction> PURCHASES = List.of(
            new Transaction(12.5, 12, 2, 0.1, false, 0, false),
            new Transaction(1500, 3, 900, 0.9, true, 5, false),
            new Transaction(240, 22, 40, 0.5, true, 1, false));

    @Test
    void baselinePlusContributionsGivesTheScore() {
        FraudDetector d = FraudDetector.train(SyntheticData.generate(10_000, 6), 6);
        for (Transaction t : PURCHASES) {
            double logOdds = d.baselineLogOdds();
            for (FraudDetector.Contribution c : d.explain(t)) logOdds += c.logOdds();
            assertEquals(d.score(t), LogisticRegression.sigmoid(logOdds), 1e-12, t.toString());
        }
    }

    @Test
    void typicalPurchaseRiskIsLowAndSitsBetweenTheExtremes() {
        FraudDetector d = FraudDetector.train(SyntheticData.generate(10_000, 6), 6);
        double base = d.baselineRisk();
        assertEquals(LogisticRegression.sigmoid(d.baselineLogOdds()), base, 1e-15);
        assertTrue(base > 0 && base < 0.5, "baseline risk was " + base);
        assertTrue(d.score(PURCHASES.get(0)) < d.score(PURCHASES.get(1)));
        assertTrue(base < d.score(PURCHASES.get(1)), "a 3am purchase 900 km away should be riskier than a typical one");
    }

    @Test
    void loadedModelKeepsTheBaseline(@TempDir Path dir) throws Exception {
        FraudDetector d = FraudDetector.train(SyntheticData.generate(5_000, 2), 2);
        Path file = dir.resolve("model.properties");
        d.save(file);
        assertEquals(d.baselineLogOdds(), FraudDetector.load(file).baselineLogOdds(), 0);
    }
}
