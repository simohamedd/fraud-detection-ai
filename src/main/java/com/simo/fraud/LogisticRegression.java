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
    private double[] validationLossHistory = new double[0];
    private int bestEpoch;

    /**
     * @throws IllegalArgumentException if the learning rate or positive weight isn't a positive
     *         number, the L2 strength is negative or not finite, or there are fewer than 1 epochs
     */
    public LogisticRegression(double learningRate, double l2, int epochs, double positiveWeight) {
        if (!(learningRate > 0 && Double.isFinite(learningRate))) {
            throw new IllegalArgumentException("learning rate must be a positive number, got " + learningRate);
        }
        if (!(l2 >= 0 && Double.isFinite(l2))) {
            throw new IllegalArgumentException("L2 strength must be zero or more, got " + l2);
        }
        if (epochs < 1) throw new IllegalArgumentException("epochs must be at least 1, got " + epochs);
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

    /**
     * Trains on rows {@code x} with labels {@code y}.
     *
     * @throws IllegalArgumentException if there are no rows, the labels don't match the rows, the
     *         rows differ in width, or a feature is NaN or infinite, which would otherwise turn every
     *         weight into NaN without any error
     */
    public LogisticRegression fit(double[][] x, boolean[] y, long seed) {
        return train(x, y, seed, null, null, 0);
    }

    /**
     * Trains like {@link #fit(double[][], boolean[], long)}, but measures the log loss on a held-out
     * set after every epoch and stops once it hasn't improved for {@code patience} epochs in a row.
     * The weights from the epoch with the lowest held-out loss are kept, so the number of epochs is
     * chosen by the data instead of fixed in advance, and training ends before the model starts to
     * fit noise in the training rows. The constructor's epoch count becomes the upper limit.
     *
     * @throws IllegalArgumentException under the same conditions as {@link #fit(double[][], boolean[], long)}
     *         for either set, if the held-out rows don't have the training width, or if
     *         {@code patience} is less than 1
     */
    public LogisticRegression fit(double[][] x, boolean[] y, long seed, double[][] xVal, boolean[] yVal, int patience) {
        if (patience < 1) throw new IllegalArgumentException("patience must be at least 1, got " + patience);
        checkRows(xVal);
        checkLabels(xVal, yVal);
        if (x != null && x.length > 0 && xVal[0].length != x[0].length) {
            throw new IllegalArgumentException("held-out rows have " + xVal[0].length + " features, training rows have " + x[0].length);
        }
        return train(x, y, seed, xVal, yVal, patience);
    }

    private LogisticRegression train(double[][] x, boolean[] y, long seed, double[][] xVal, boolean[] yVal, int patience) {
        checkRows(x);
        checkLabels(x, y);
        int n = x.length, d = x[0].length, batch = 64;
        w = new double[d];
        b = 0;
        lossHistory = new double[epochs];
        validationLossHistory = new double[xVal == null ? 0 : epochs];
        double[] bestW = w.clone();
        double bestB = b, bestLoss = Double.POSITIVE_INFINITY;
        bestEpoch = epochs;
        int ran = epochs;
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
            if (xVal == null) continue;
            double v = heldOutLoss(xVal, yVal);
            validationLossHistory[epoch] = v;
            if (v < bestLoss) {
                bestLoss = v;
                bestW = w.clone();
                bestB = b;
                bestEpoch = epoch + 1;
            } else if (epoch + 1 - bestEpoch >= patience) {
                ran = epoch + 1;
                break;
            }
        }
        if (xVal != null) {
            w = bestW;
            b = bestB;
            lossHistory = java.util.Arrays.copyOf(lossHistory, ran);
            validationLossHistory = java.util.Arrays.copyOf(validationLossHistory, ran);
        }
        // Weighting positives by k multiplies the odds the model learns by k. Taking log(k) off the
        // bias undoes that, so probabilities match the real class balance; the ranking is unchanged.
        b -= Math.log(positiveWeight);
        return this;
    }

    private static void checkLabels(double[][] x, boolean[] y) {
        if (y == null || y.length != x.length) {
            throw new IllegalArgumentException("got " + x.length + " rows but " + (y == null ? 0 : y.length) + " labels");
        }
    }

    /**
     * Plain log loss on held-out rows using the probabilities the model will actually report, that
     * is with the class-weight shift already taken off the bias. Every row counts the same and there
     * is no L2 penalty, since this measures how well the model generalises, not what it is minimising.
     */
    private double heldOutLoss(double[][] x, boolean[] y) {
        double shift = Math.log(positiveWeight), loss = 0;
        for (int i = 0; i < x.length; i++) {
            double z = dot(x[i]) - shift;
            loss += softplus(y[i] ? -z : z);
        }
        return loss / x.length;
    }

    /** Restores a model trained earlier. */
    static LogisticRegression fromWeights(double[] weights, double bias) {
        // The training settings are never used by a restored model.
        LogisticRegression m = new LogisticRegression(1, 0, 1, 1);
        m.w = weights.clone();
        m.b = bias;
        return m;
    }

    /**
     * Probability that the example is positive (fraud).
     *
     * @throws IllegalArgumentException if the row doesn't have one value per weight
     */
    public double predictProbability(double[] row) {
        if (w == null) throw new IllegalStateException("Call fit() first");
        if (row.length != w.length) {
            throw new IllegalArgumentException("expected " + w.length + " features, got " + row.length);
        }
        return sigmoid(dot(row));
    }

    /**
     * Checks that {@code x} is a non-empty table of finite numbers with the same width in every row.
     * Shared with {@link StandardScaler}, which sees the same rows first.
     */
    static void checkRows(double[][] x) {
        if (x == null || x.length == 0) throw new IllegalArgumentException("no training rows");
        int d = x[0].length;
        if (d == 0) throw new IllegalArgumentException("rows have no features");
        for (int i = 0; i < x.length; i++) {
            if (x[i].length != d) {
                throw new IllegalArgumentException("row " + i + " has " + x[i].length + " features, expected " + d);
            }
            for (int j = 0; j < d; j++) {
                if (!Double.isFinite(x[i][j])) {
                    throw new IllegalArgumentException("row " + i + " has a non-finite value for feature " + j + ": " + x[i][j]);
                }
            }
        }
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

    /**
     * Log loss on the held-out set after each epoch, when trained with early stopping; empty
     * otherwise. Its lowest point is {@link #bestEpoch()}, and the epochs after it are the ones
     * that ran without improving before training stopped.
     */
    public double[] validationLossHistory() {
        return validationLossHistory.clone();
    }

    /**
     * The epoch (counting from 1) whose weights the model kept: the one with the lowest held-out
     * loss under early stopping, otherwise the last one. 0 for a model that was restored rather
     * than trained.
     */
    public int bestEpoch() {
        return bestEpoch;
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
