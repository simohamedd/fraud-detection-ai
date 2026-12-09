package com.simo.fraud;

import java.util.Random;

/**
 * Binary logistic regression trained with mini-batch gradient descent and L2 regularisation.
 * Positive examples can be weighted more heavily, which matters when fraud is rare. The weighting
 * only shapes training: after fitting, the bias is corrected so {@link #predictProbability} still
 * gives probabilities on the real class balance rather than the reweighted one.
 */
public class LogisticRegression {

    private final double learningRate;
    private final double l2;
    private final int epochs;
    private final double positiveWeight;
    private double[] w;
    private double b;
    private double[] lossHistory = new double[0];

    public LogisticRegression(double learningRate, double l2, int epochs, double positiveWeight) {
        if (!(positiveWeight > 0 && Double.isFinite(positiveWeight))) {
            throw new IllegalArgumentException("positive weight must be a positive number, got " + positiveWeight);
        }
        this.learningRate = learningRate;
        this.l2 = l2;
        this.epochs = epochs;
        this.positiveWeight = positiveWeight;
    }

    /** Positive weight = negatives / positives, so both classes count equally in the loss. */
    public static double balancedWeight(boolean[] y) {
        int pos = 0;
        for (boolean v : y) if (v) pos++;
        return pos == 0 ? 1 : (double) (y.length - pos) / pos;
    }

    public LogisticRegression fit(double[][] x, boolean[] y, long seed) {
        int n = x.length, d = x[0].length, batch = 64;
        w = new double[d];
        b = 0;
        lossHistory = new double[epochs];
        int[] idx = new int[n];
        for (int i = 0; i < n; i++) idx[i] = i;
        Random r = new Random(seed);
        for (int epoch = 0; epoch < epochs; epoch++) {
            shuffle(idx, r);
            for (int start = 0; start < n; start += batch) {
                int end = Math.min(n, start + batch);
                double[] gw = new double[d];
                double gb = 0, total = 0;
                for (int k = start; k < end; k++) {
                    int i = idx[k];
                    double weight = y[i] ? positiveWeight : 1;
                    double err = (sigmoid(dot(x[i])) - (y[i] ? 1 : 0)) * weight;
                    for (int j = 0; j < d; j++) gw[j] += err * x[i][j];
                    gb += err;
                    total += weight;
                }
                for (int j = 0; j < d; j++) w[j] -= learningRate * (gw[j] / total + l2 * w[j]);
                b -= learningRate * gb / total;
            }
            lossHistory[epoch] = objective(x, y);
        }
        // Weighting positives by k multiplies the odds the model learns by k. Taking log(k) off the
        // bias undoes that, so probabilities match the real class balance; the ranking is unchanged.
        b -= Math.log(positiveWeight);
        return this;
    }

    /** Restores a model trained earlier. */
    static LogisticRegression fromWeights(double[] weights, double bias) {
        LogisticRegression m = new LogisticRegression(0, 0, 0, 1);
        m.w = weights.clone();
        m.b = bias;
        return m;
    }

    /** Probability that the example is positive (fraud). */
    public double predictProbability(double[] row) {
        if (w == null) throw new IllegalStateException("Call fit() first");
        return sigmoid(dot(row));
    }

    public double[] weights() {
        return w.clone();
    }

    public double bias() {
        return b;
    }

    /**
     * The training objective after each epoch: the class-weighted log loss on the training rows
     * plus the L2 penalty, which is what gradient descent is minimising. It should fall quickly and
     * then level off; if it is still dropping at the last epoch, more epochs would help, and if it
     * jumps around or rises, the learning rate is too high. Measured before the bias correction,
     * so it reflects the reweighted problem the model was trained on. Empty for a model that was
     * restored rather than trained.
     */
    public double[] lossHistory() {
        return lossHistory.clone();
    }

    private double objective(double[][] x, boolean[] y) {
        double loss = 0, total = 0;
        for (int i = 0; i < x.length; i++) {
            double z = dot(x[i]);
            double weight = y[i] ? positiveWeight : 1;
            // -log(sigmoid(z)) for a positive, -log(1 - sigmoid(z)) for a negative, without overflow.
            loss += weight * softplus(y[i] ? -z : z);
            total += weight;
        }
        double penalty = 0;
        for (double v : w) penalty += v * v;
        return loss / total + l2 / 2 * penalty;
    }

    private static double softplus(double t) {
        return t > 0 ? t + Math.log1p(Math.exp(-t)) : Math.log1p(Math.exp(t));
    }

    private double dot(double[] row) {
        double s = b;
        for (int j = 0; j < w.length; j++) s += w[j] * row[j];
        return s;
    }

    static double sigmoid(double z) {
        if (z >= 0) return 1 / (1 + Math.exp(-z));
        double e = Math.exp(z);
        return e / (1 + e);
    }

    private static void shuffle(int[] a, Random r) {
        for (int i = a.length - 1; i > 0; i--) {
            int j = r.nextInt(i + 1);
            int t = a[i]; a[i] = a[j]; a[j] = t;
        }
    }
}
