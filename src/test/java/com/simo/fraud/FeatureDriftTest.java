package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.Test;

class FeatureDriftTest {

    private final List<Transaction> all = SyntheticData.generate(12_000, 21);
    private final List<Transaction> reference = all.subList(0, 6_000);
    private final List<Transaction> recent = all.subList(6_000, 12_000);

    @Test
    void trafficFromTheSameSourceIsStableOnEverySignal() {
        List<FraudDetector.Drift> drift = FraudDetector.featureDrift(reference, recent, 10);
        assertEquals(Transaction.FEATURES.length, drift.size());
        for (FraudDetector.Drift d : drift) assertTrue(d.psi() < 0.1, d.feature() + " drifted: " + d.psi());
    }

    @Test
    void largerAmountsShowUpAsTheBiggestShift() {
        List<Transaction> bigger = recent.stream()
                .map(t -> new Transaction(t.amount() * 3, t.hourOfDay(), t.distanceFromHomeKm(), t.merchantRisk(),
                        t.online(), t.txLastHour(), t.fraud()))
                .toList();
        List<FraudDetector.Drift> drift = FraudDetector.featureDrift(reference, bigger, 10);
        assertEquals("log amount", drift.get(0).feature());
        assertTrue(drift.get(0).psi() > 0.25, "psi was " + drift.get(0).psi());
        for (FraudDetector.Drift d : drift.subList(1, drift.size())) assertTrue(d.psi() < 0.1, d.feature() + ": " + d.psi());
    }

    @Test
    void aRareYesNoSignalBecomingCommonIsCaught() {
        // Only a few percent of purchases are at night, so ten quantile cuts would all land on "no"
        // and hide the shift. Here a third of recent purchases move to 2am.
        double nightShare = reference.stream().filter(t -> t.hourOfDay() < 6 || t.hourOfDay() >= 23).count()
                / (double) reference.size();
        assertTrue(nightShare < 0.1, "night share was " + nightShare);
        List<Transaction> nocturnal = new java.util.ArrayList<>();
        for (int i = 0; i < recent.size(); i++) {
            Transaction t = recent.get(i);
            nocturnal.add(i % 3 == 0
                    ? new Transaction(t.amount(), 2, t.distanceFromHomeKm(), t.merchantRisk(), t.online(), t.txLastHour(), t.fraud())
                    : t);
        }
        FraudDetector.Drift top = FraudDetector.featureDrift(reference, nocturnal, 10).get(0);
        assertEquals("night time", top.feature());
        assertTrue(top.psi() > 0.25, "psi was " + top.psi());
    }

    @Test
    void aSignalThatWasConstantInTheReferenceCanStillDrift() {
        // With no night-time purchases in the reference, the old grouping had a single group and
        // reported a PSI of 0 however much recent traffic moved to the middle of the night.
        List<Transaction> daytime = reference.stream().filter(t -> t.hourOfDay() >= 6 && t.hourOfDay() < 23).toList();
        List<Transaction> nocturnal = new java.util.ArrayList<>();
        for (int i = 0; i < recent.size(); i++) {
            Transaction t = recent.get(i);
            nocturnal.add(i % 3 == 0
                    ? new Transaction(t.amount(), 2, t.distanceFromHomeKm(), t.merchantRisk(), t.online(), t.txLastHour(), t.fraud())
                    : t);
        }
        FraudDetector.Drift top = FraudDetector.featureDrift(daytime, nocturnal, 10).get(0);
        assertEquals("night time", top.feature());
        assertTrue(top.psi() > 0.25, "psi was " + top.psi());
    }

    @Test
    void valuesTheReferenceNeverTookCountAsAShift() {
        List<Transaction> calm = reference.stream().filter(t -> t.txLastHour() <= 2).toList();
        List<Transaction> bursts = new java.util.ArrayList<>();
        for (int i = 0; i < recent.size(); i++) {
            Transaction t = recent.get(i);
            bursts.add(i % 5 == 0
                    ? new Transaction(t.amount(), t.hourOfDay(), t.distanceFromHomeKm(), t.merchantRisk(), t.online(), 10, t.fraud())
                    : t);
        }
        FraudDetector.Drift top = FraudDetector.featureDrift(calm, bursts, 10).get(0);
        assertEquals("tx last hour", top.feature());
        assertTrue(top.psi() > 1, "psi was " + top.psi());
    }

    @Test
    void levelCutsGiveEachValueAndEachGapItsOwnGroup() {
        assertArrayEquals(new double[] {0, Double.MIN_VALUE, 1, Math.nextUp(1.0)}, FraudDetector.levelCuts(new double[] {0, 1}));
        // Neighbouring doubles have nothing between them, so no gap group is added there.
        double next = Math.nextUp(1.0);
        assertArrayEquals(new double[] {1, next, Math.nextUp(next)}, FraudDetector.levelCuts(new double[] {1, next}));
    }

    @Test
    void sortedBiggestShiftFirst() {
        List<FraudDetector.Drift> drift = FraudDetector.featureDrift(reference, recent, 10);
        for (int i = 1; i < drift.size(); i++) assertTrue(drift.get(i - 1).psi() >= drift.get(i).psi());
    }

    @Test
    void rejectsBadInput() {
        assertThrows(IllegalArgumentException.class, () -> FraudDetector.featureDrift(List.of(), recent, 10));
        assertThrows(IllegalArgumentException.class, () -> FraudDetector.featureDrift(reference, List.of(), 10));
        assertThrows(IllegalArgumentException.class, () -> FraudDetector.featureDrift(reference, recent, 1));
    }
}
