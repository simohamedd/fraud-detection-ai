package com.simo.fraud;

import java.util.Arrays;
import java.util.Random;

/**
 * Bootstrap confidence intervals for evaluation metrics. With fraud this rare, a test set of a few
 * thousand purchases holds only a couple of hundred frauds, so average precision or recall can move
 * by several points on another sample. An interval shows how much of a difference between two runs
 * is real.
 */
public final class Bootstrap {

    /** Any metric computed from scores and labels, such as {@code Metrics::averagePrecision}. */
    @FunctionalInterface
    public interface Metric {
        double of(double[] scores, boolean[] y);
    }

    /** The metric on the full data, and the range it fell in across resamples. */
    public record Interval(double estimate, double lower, double upper) {
        public double width() { return upper - lower; }

        /** Whether {@code value} lies within the interval, ends included. */
        public boolean contains(double value) { return lower <= value && value <= upper; }
    }

    private Bootstrap() {
    }

    /**
     * Resamples the examples with replacement {@code resamples} times, recomputes the metric on
     * each resample, and returns the central {@code confidence} share of the results (the 2.5th to
     * 97.5th percentile for 0.95). Positives and negatives are resampled separately, so every
     * resample keeps the original number of each: ranking metrics always have both classes to
     * compare, and the fraud rate doesn't wander. The same seed gives the same interval.
     *
     * @throws IllegalArgumentException if the inputs differ in length or lack either class, there
     *         are fewer than 10 resamples, the confidence isn't strictly between 0 and 1, or the
     *         metric returns NaN on a resample
     */
    public static Interval interval(double[] scores, boolean[] y, Metric metric, int resamples, double confidence, long seed) {
        if (scores.length != y.length) throw new IllegalArgumentException("scores and labels differ in length");
        double[] s = new double[y.length];
        return run(y, resamples, confidence, seed,
                (pick, l) -> metric.of(fill(s, scores, pick), l),
                metric.of(scores.clone(), y.clone()));
    }

    /**
     * Paired bootstrap for the difference {@code metric(scoresA) - metric(scoresB)} between two
     * models scored on the same examples. Each resample draws one set of examples and scores both
     * models on it, so the luck of the draw (an easy or a hard handful of frauds) cancels out and
     * only the gap between the models is left. That makes it far tighter than comparing two
     * separate {@link #interval}s: two models whose own intervals overlap almost completely can
     * still be reliably different. If the interval doesn't {@link Interval#contains contain} 0,
     * model A really is better (above 0) or worse (below 0) on this kind of data. Resampling keeps
     * the class counts, as in {@link #interval}, and the same seed gives the same interval.
     *
     * @throws IllegalArgumentException if the three arrays differ in length or the labels lack
     *         either class, there are fewer than 10 resamples, the confidence isn't strictly
     *         between 0 and 1, or the metric returns NaN on a resample
     */
    public static Interval difference(double[] scoresA, double[] scoresB, boolean[] y, Metric metric,
                                      int resamples, double confidence, long seed) {
        if (scoresA.length != y.length || scoresB.length != y.length) {
            throw new IllegalArgumentException("got " + scoresA.length + " and " + scoresB.length
                    + " scores but " + y.length + " labels");
        }
        double[] a = new double[y.length], b = new double[y.length];
        return run(y, resamples, confidence, seed,
                (pick, l) -> metric.of(fill(a, scoresA, pick), l) - metric.of(fill(b, scoresB, pick), l.clone()),
                metric.of(scoresA.clone(), y.clone()) - metric.of(scoresB.clone(), y.clone()));
    }

    /** Computes one bootstrap statistic from the chosen example indices and their labels. */
    private interface Resampled {
        double of(int[] pick, boolean[] labels);
    }

    private static Interval run(boolean[] y, int resamples, double confidence, long seed, Resampled statistic, double estimate) {
        if (resamples < 10) throw new IllegalArgumentException("need at least 10 resamples, got " + resamples);
        if (!(confidence > 0 && confidence < 1)) {
            throw new IllegalArgumentException("confidence must be between 0 and 1, got " + confidence);
        }
        int[] pos = indices(y, true);
        int[] neg = indices(y, false);
        if (pos.length == 0 || neg.length == 0) {
            throw new IllegalArgumentException("need both positive and negative examples to resample");
        }
        Random r = new Random(seed);
        int[] pick = new int[y.length];
        boolean[] l = new boolean[y.length];
        Arrays.fill(l, 0, pos.length, true);
        double[] results = new double[resamples];
        for (int k = 0; k < resamples; k++) {
            for (int i = 0; i < pos.length; i++) pick[i] = pos[r.nextInt(pos.length)];
            for (int i = 0; i < neg.length; i++) pick[pos.length + i] = neg[r.nextInt(neg.length)];
            double v = statistic.of(pick, l.clone());
            if (Double.isNaN(v)) throw new IllegalArgumentException("metric returned NaN on resample " + k);
            results[k] = v;
        }
        Arrays.sort(results);
        double tail = (1 - confidence) / 2;
        return new Interval(estimate, quantile(results, tail), quantile(results, 1 - tail));
    }

    /** Copies the picked scores into {@code into} and returns a fresh copy the metric is free to modify. */
    private static double[] fill(double[] into, double[] scores, int[] pick) {
        for (int i = 0; i < pick.length; i++) into[i] = scores[pick[i]];
        return into.clone();
    }

    /** Linear interpolation between the closest ranks, as most statistics packages do by default. */
    static double quantile(double[] sorted, double q) {
        double pos = q * (sorted.length - 1);
        int lo = (int) Math.floor(pos);
        int hi = Math.min(lo + 1, sorted.length - 1);
        return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
    }

    private static int[] indices(boolean[] y, boolean value) {
        return java.util.stream.IntStream.range(0, y.length).filter(i -> y[i] == value).toArray();
    }
}
