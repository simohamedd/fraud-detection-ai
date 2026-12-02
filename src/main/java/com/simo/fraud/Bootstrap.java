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
        double[] s = new double[y.length];
        boolean[] l = new boolean[y.length];
        Arrays.fill(l, 0, pos.length, true);
        double[] results = new double[resamples];
        for (int k = 0; k < resamples; k++) {
            for (int i = 0; i < pos.length; i++) s[i] = scores[pos[r.nextInt(pos.length)]];
            for (int i = 0; i < neg.length; i++) s[pos.length + i] = scores[neg[r.nextInt(neg.length)]];
            double v = metric.of(s.clone(), l.clone());
            if (Double.isNaN(v)) throw new IllegalArgumentException("metric returned NaN on resample " + k);
            results[k] = v;
        }
        Arrays.sort(results);
        double tail = (1 - confidence) / 2;
        return new Interval(metric.of(scores.clone(), y.clone()), quantile(results, tail), quantile(results, 1 - tail));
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
