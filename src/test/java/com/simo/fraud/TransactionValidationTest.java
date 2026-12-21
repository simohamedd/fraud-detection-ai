package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class TransactionValidationTest {

    private static void rejected(String expected, Runnable create) {
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class, create::run);
        assertTrue(e.getMessage().contains(expected), e.getMessage());
    }

    @Test
    void impossibleAmountsAreRejected() {
        rejected("amount", () -> new Transaction(-50, 12, 2, 0.2, false, 0, false));
        rejected("amount", () -> new Transaction(Double.NaN, 12, 2, 0.2, false, 0, false));
        rejected("amount", () -> new Transaction(Double.POSITIVE_INFINITY, 12, 2, 0.2, false, 0, false));
    }

    @Test
    void hourMustBeOnTheClock() {
        rejected("hour", () -> new Transaction(20, -1, 2, 0.2, false, 0, false));
        rejected("hour", () -> new Transaction(20, 24, 2, 0.2, false, 0, false));
    }

    @Test
    void distanceMustBeZeroOrMore() {
        rejected("distance", () -> new Transaction(20, 12, -3, 0.2, false, 0, false));
        rejected("distance", () -> new Transaction(20, 12, Double.NaN, 0.2, false, 0, false));
    }

    @Test
    void merchantRiskMustBeBetweenZeroAndOne() {
        rejected("merchant risk", () -> new Transaction(20, 12, 2, -0.1, false, 0, false));
        rejected("merchant risk", () -> new Transaction(20, 12, 2, 1.5, false, 0, false));
        rejected("merchant risk", () -> new Transaction(20, 12, 2, Double.NaN, false, 0, false));
    }

    @Test
    void purchaseCountCantBeNegative() {
        rejected("last hour", () -> new Transaction(20, 12, 2, 0.2, false, -1, false));
    }

    @Test
    void edgeValuesAreAccepted() {
        assertDoesNotThrow(() -> new Transaction(0, 0, 0, 0, false, 0, false));
        assertDoesNotThrow(() -> new Transaction(25_000, 23, 12_000, 1, true, 40, true));
    }

    @Test
    void everyValidTransactionScoresAProbability() {
        // The point of the checks: anything that can be built scores a real number, so it can be flagged.
        FraudDetector d = FraudDetector.train(SyntheticData.generate(2_000, 9), 9);
        for (Transaction t : new Transaction[] {
                new Transaction(0, 0, 0, 0, false, 0, false),
                new Transaction(25_000, 23, 12_000, 1, true, 40, false)}) {
            double s = d.score(t);
            assertTrue(s >= 0 && s <= 1, "score " + s);
        }
    }
}
