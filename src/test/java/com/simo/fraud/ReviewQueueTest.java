package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Comparator;
import java.util.List;
import org.junit.jupiter.api.Test;

class ReviewQueueTest {

    private static final List<Transaction> ALL = SyntheticData.generate(30_000, 7);
    private static final List<Transaction> TEST = ALL.subList(24_000, 30_000);
    private static final FraudDetector DETECTOR = trained();

    private static FraudDetector trained() {
        FraudDetector d = FraudDetector.train(ALL.subList(0, 18_000), 7);
        d.calibrate(ALL.subList(18_000, 24_000));
        return d;
    }

    @Test
    void holdsExactlyTheFlaggedTransactions() {
        List<FraudDetector.Alert> queue = DETECTOR.reviewQueue(TEST);
        long flagged = TEST.stream().filter(DETECTOR::isFraud).count();
        assertEquals(flagged, queue.size());
        for (FraudDetector.Alert a : queue) {
            assertTrue(DETECTOR.isFraud(a.transaction()));
            assertEquals(DETECTOR.score(a.transaction()), a.risk(), 1e-12);
            assertEquals(a.risk() * a.transaction().amount(), a.expectedLoss(), 1e-9);
        }
    }

    @Test
    void biggestExpectedLossFirst() {
        List<FraudDetector.Alert> queue = DETECTOR.reviewQueue(TEST);
        for (int i = 1; i < queue.size(); i++) {
            assertTrue(queue.get(i - 1).expectedLoss() >= queue.get(i).expectedLoss());
        }
    }

    @Test
    void largeRiskyPurchaseGoesAheadOfASmallerOneWithHigherRisk() {
        Transaction small = new Transaction(5, 3, 820, 0.9, true, 6, false);
        Transaction large = new Transaction(2_000, 14, 400, 0.6, true, 2, false);
        assertTrue(DETECTOR.score(small) > DETECTOR.score(large), "test setup: the small one should be riskier");
        List<FraudDetector.Alert> queue = DETECTOR.reviewQueue(List.of(small, large));
        assertEquals(2, queue.size());
        assertSame(large, queue.get(0).transaction());
    }

    @Test
    void reviewingInThisOrderCatchesMoreFraudValueThanByRiskAlone() {
        List<FraudDetector.Alert> queue = DETECTOR.reviewQueue(TEST);
        List<FraudDetector.Alert> byRisk = queue.stream()
                .sorted(Comparator.comparingDouble(FraudDetector.Alert::risk).reversed()).toList();
        assertTrue(fraudValue(queue, 25) > fraudValue(byRisk, 25),
                fraudValue(queue, 25) + " vs " + fraudValue(byRisk, 25));
    }

    @Test
    void tiesKeepTheOrderGiven() {
        Transaction first = new Transaction(940, 3, 820, 0.8, true, 4, false);
        Transaction second = new Transaction(940, 3, 820, 0.8, true, 4, true);
        List<FraudDetector.Alert> queue = DETECTOR.reviewQueue(List.of(first, second));
        assertSame(first, queue.get(0).transaction());
        assertSame(second, queue.get(1).transaction());
    }

    @Test
    void nothingFlaggedGivesAnEmptyQueue() {
        assertTrue(DETECTOR.reviewQueue(List.of(new Transaction(18.40, 13, 3, 0.15, false, 0, false))).isEmpty());
        assertTrue(DETECTOR.reviewQueue(List.of()).isEmpty());
    }

    @Test
    void rejectsMisuse() {
        assertThrows(IllegalStateException.class, () -> new FraudDetector().reviewQueue(TEST));
        assertThrows(IllegalArgumentException.class, () -> DETECTOR.reviewQueue(null));
    }

    private static double fraudValue(List<FraudDetector.Alert> queue, int n) {
        return queue.stream().limit(n).filter(a -> a.transaction().fraud()).mapToDouble(a -> a.transaction().amount()).sum();
    }
}
