package com.simo.fraud;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Properties;
import java.io.Reader;
import java.io.Writer;
import java.util.Comparator;
import java.util.List;
import java.util.Random;
import java.util.UUID;

/** Ties together feature scaling, the model and a decision threshold. */
public class FraudDetector {

    private final StandardScaler scaler;
    private final LogisticRegression model;
    private double threshold = 0.5;
    private boolean trained;

    public FraudDetector() {
        this(new LogisticRegression(0.1, 1e-4, 40, 1));
    }

    FraudDetector(LogisticRegression model) {
        this(new StandardScaler(), model);
    }

    private FraudDetector(StandardScaler scaler, LogisticRegression model) {
        this.scaler = scaler;
        this.model = model;
    }

    /**
     * Saves the trained model (scaling, weights and threshold) as a small text file.
     *
     * <p>The model is written to a temporary file next to {@code file} and then moved into place,
     * so a crash or a full disk part-way through never leaves a half-written model behind: the
     * file holds either the previous model or the new one, and {@link #load} never sees a
     * truncated mix. If the save fails, the temporary file is removed and any existing model at
     * {@code file} is left as it was.
     *
     * @throws IOException if the file can't be written or moved into place
     */
    public void save(Path file) throws IOException {
        requireTrained("save");
        Properties p = new Properties();
        p.setProperty("features", String.join(",", Transaction.FEATURES));
        p.setProperty("mean", join(scaler.mean()));
        p.setProperty("std", join(scaler.std()));
        p.setProperty("weights", join(model.weights()));
        p.setProperty("bias", Double.toString(model.bias()));
        p.setProperty("threshold", Double.toString(threshold));
        Path target = file.toAbsolutePath();
        // Same directory, so the final move is a rename rather than a copy across file systems.
        Path tmp = target.resolveSibling(target.getFileName() + "." + UUID.randomUUID() + ".tmp");
        try {
            try (Writer w = Files.newBufferedWriter(tmp, StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
                p.store(w, "Fraud detection model");
            }
            try {
                Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException e) {
                // Some file systems can't rename atomically; a plain replace is still better than writing in place.
                Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING);
            }
        } finally {
            Files.deleteIfExists(tmp);
        }
    }

    /**
     * Loads a model saved with {@link #save(Path)}, ready to score without retraining.
     *
     * @throws IOException if the file can't be read, or is incomplete or damaged in a way that
     *         would make the detector crash or stop flagging fraud
     */
    public static FraudDetector load(Path file) throws IOException {
        Properties p = new Properties();
        try (Reader r = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            p.load(r);
        }
        if (!String.join(",", Transaction.FEATURES).equals(p.getProperty("features"))) {
            throw new IOException("This model was saved with different features and can't be loaded");
        }
        int n = Transaction.FEATURES.length;
        double[] mean = values(p, "mean", n);
        double[] std = values(p, "std", n);
        for (int j = 0; j < n; j++) {
            if (!(std[j] > 0)) {
                throw new IOException("Model file has a non-positive std for " + Transaction.FEATURES[j] + ": " + std[j]);
            }
        }
        double[] weights = values(p, "weights", n);
        double bias = value(p, "bias");
        double threshold = value(p, "threshold");
        // calibrateForAlertRate sets the threshold one step above 1 when even scores of exactly 1
        // would go over the budget, so nothing is flagged. That is the detector's own output and
        // has to load back; anything further out of range is still a damaged file.
        if (threshold < 0 || threshold > Math.nextUp(1.0)) {
            throw new IOException("Model file has a threshold outside 0-1: " + threshold);
        }
        FraudDetector d = new FraudDetector(StandardScaler.of(mean, std), LogisticRegression.fromWeights(weights, bias));
        d.threshold = threshold;
        d.trained = true;
        return d;
    }

    private static String join(double[] v) {
        return String.join(",", Arrays.stream(v).mapToObj(Double::toString).toList());
    }

    private static double[] values(Properties p, String key, int expected) throws IOException {
        String raw = required(p, key);
        String[] parts = raw.split(",", -1);
        if (parts.length != expected) {
            throw new IOException("Model file has " + parts.length + " values for '" + key + "', expected " + expected);
        }
        double[] out = new double[expected];
        for (int j = 0; j < expected; j++) out[j] = parse(key + "[" + j + "]", parts[j]);
        return out;
    }

    private static double value(Properties p, String key) throws IOException {
        return parse(key, required(p, key));
    }

    private static String required(Properties p, String key) throws IOException {
        String v = p.getProperty(key);
        if (v == null || v.isBlank()) throw new IOException("Model file is missing '" + key + "'");
        return v;
    }

    private static double parse(String name, String text) throws IOException {
        double v;
        try {
            v = Double.parseDouble(text.trim());
        } catch (NumberFormatException e) {
            throw new IOException("Model file has an invalid number for " + name + ": '" + text + "'", e);
        }
        if (!Double.isFinite(v)) throw new IOException("Model file has a non-finite value for " + name + ": " + v);
        return v;
    }

    /**
     * Trains a detector on labelled transactions.
     *
     * @throws IllegalArgumentException if the data is empty or doesn't contain both fraud and
     *         genuine purchases, since there would be nothing for the model to separate
     */
    public static FraudDetector train(List<Transaction> data, long seed) {
        requireBothClasses(data, "Training data");
        double[][] x = features(data);
        boolean[] y = labels(data);
        FraudDetector d = new FraudDetector(new LogisticRegression(0.1, 1e-4, 40, LogisticRegression.balancedWeight(y)));
        d.scaler.fit(x);
        d.model.fit(d.scaler.transform(x), y, seed);
        d.trained = true;
        return d;
    }

    /** Upper limit on epochs when training stops early; the held-out loss normally levels off well before it. */
    static final int MAX_EPOCHS = 200;

    /** How many epochs in a row the held-out loss may fail to improve before training stops. */
    static final int PATIENCE = 5;

    /**
     * Trains a detector, using {@code validation} to decide when to stop: after each epoch the log
     * loss on the validation set is measured, training stops once it hasn't improved for
     * {@value #PATIENCE} epochs (or after {@value #MAX_EPOCHS}), and the weights from the best epoch
     * are kept. {@link #train(List, long)} always runs 40 epochs, which may be too few on a harder
     * problem or more than needed on an easy one. The validation set is scaled with the training
     * statistics and never trained on, so it can still be used to {@link #calibrate} the threshold.
     *
     * @throws IllegalArgumentException if either set is empty or doesn't contain both fraud and
     *         genuine purchases
     */
    public static FraudDetector train(List<Transaction> data, List<Transaction> validation, long seed) {
        requireBothClasses(data, "Training data");
        requireBothClasses(validation, "Validation data");
        double[][] x = features(data);
        boolean[] y = labels(data);
        FraudDetector d = new FraudDetector(new LogisticRegression(0.1, 1e-4, MAX_EPOCHS, LogisticRegression.balancedWeight(y)));
        d.scaler.fit(x);
        d.model.fit(d.scaler.transform(x), y, seed, d.scaler.transform(features(validation)), labels(validation), PATIENCE);
        d.trained = true;
        return d;
    }

    /**
     * Chooses the threshold that maximises F1 on a held-out validation set.
     *
     * @throws IllegalArgumentException if the set is empty or lacks fraud or genuine purchases;
     *         the current threshold is kept in that case
     */
    public void calibrate(List<Transaction> validation) {
        requireTrained("calibrate");
        requireBothClasses(validation, "Validation data");
        threshold = Metrics.bestF1Threshold(scores(validation), labels(validation));
    }

    /**
     * Sets the threshold to the highest value that still catches {@code targetRecall} of the fraud
     * in a held-out validation set, keeping false alarms as low as that target allows.
     *
     * @throws IllegalArgumentException if the target isn't in (0, 1] or the set is empty or lacks
     *         fraud or genuine purchases; the current threshold is kept in that case
     */
    public void calibrateForRecall(List<Transaction> validation, double targetRecall) {
        requireTrained("calibrate");
        requireBothClasses(validation, "Validation data");
        threshold = Metrics.thresholdForRecall(scores(validation), labels(validation), targetRecall);
    }

    /**
     * Sets the lowest threshold at which at least {@code targetPrecision} of the alerts on a
     * held-out validation set are fraud, catching as much fraud as that share of false alarms allows.
     *
     * @throws IllegalArgumentException if the target isn't in (0, 1], the set is empty or lacks
     *         fraud or genuine purchases, or no threshold reaches the target on it; the current
     *         threshold is kept in that case
     */
    public void calibrateForPrecision(List<Transaction> validation, double targetPrecision) {
        requireTrained("calibrate");
        requireBothClasses(validation, "Validation data");
        threshold = Metrics.thresholdForPrecision(scores(validation), labels(validation), targetPrecision);
    }

    /**
     * Sets the threshold that costs the least on a held-out validation set, where a missed fraud
     * loses its amount and each false alarm costs {@code reviewCost} (an analyst's time, a call to
     * the customer). Large frauds then count for more than small ones, which F1 ignores.
     *
     * @throws IllegalArgumentException if the review cost isn't a positive number or the set is
     *         empty or lacks fraud or genuine purchases; the current threshold is kept in that case
     */
    public void calibrateForCost(List<Transaction> validation, double reviewCost) {
        requireTrained("calibrate");
        requireBothClasses(validation, "Validation data");
        threshold = Metrics.minCostThreshold(scores(validation), labels(validation), amounts(validation), reviewCost);
    }

    /**
     * Sets the lowest threshold that flags at most {@code maxAlertRate} of a held-out set, for when
     * the review team can only handle a fixed share of transactions. Labels aren't needed, so recent
     * unlabelled traffic works as well as a validation set.
     *
     * @throws IllegalArgumentException if the rate isn't in (0, 1] or the set is empty; the current
     *         threshold is kept in that case
     */
    public void calibrateForAlertRate(List<Transaction> recent, double maxAlertRate) {
        requireTrained("calibrate");
        if (recent == null || recent.isEmpty()) throw new IllegalArgumentException("Transactions to calibrate on are empty");
        threshold = Metrics.thresholdForAlertRate(scores(recent), maxAlertRate);
    }

    private static void requireBothClasses(List<Transaction> data, String what) {
        if (data == null || data.isEmpty()) throw new IllegalArgumentException(what + " is empty");
        long fraud = data.stream().filter(Transaction::fraud).count();
        if (fraud == 0) {
            throw new IllegalArgumentException(what + " has no fraud examples among " + data.size() + " transactions");
        }
        if (fraud == data.size()) {
            throw new IllegalArgumentException(what + " has no genuine purchases among " + data.size() + " transactions");
        }
    }

    /** Whether the detector has been trained or loaded and can score transactions. */
    public boolean isTrained() {
        return trained;
    }

    private void requireTrained(String action) {
        if (!trained) {
            throw new IllegalStateException("Can't " + action + " an untrained detector: use FraudDetector.train() or load() first");
        }
    }

    public double score(Transaction t) {
        requireTrained("score with");
        return scoreFeatures(t.features());
    }

    private double scoreFeatures(double[] features) {
        return model.predictProbability(scaler.transform(features));
    }

    public boolean isFraud(Transaction t) {
        return score(t) >= threshold;
    }

    public double[] scores(List<Transaction> data) {
        return data.stream().mapToDouble(this::score).toArray();
    }

    /** A flagged transaction with its risk and the amount the bank expects to lose by approving it. */
    public record Alert(Transaction transaction, double risk, double expectedLoss) { }

    /**
     * The transactions this detector flags, in the order an analyst should review them: highest
     * expected loss (risk times amount) first. Risk alone would put a £5 purchase at 90% ahead of a
     * £2,000 one at 60%, though the second stands to lose far more. Since the risk scores are real
     * probabilities, risk times amount is what approving the purchase is expected to cost. Ties go
     * to the higher risk, then to the order the transactions were given in.
     *
     * @throws IllegalArgumentException if {@code data} is null
     */
    public List<Alert> reviewQueue(List<Transaction> data) {
        requireTrained("build a review queue with");
        if (data == null) throw new IllegalArgumentException("Transactions to review are null");
        List<Alert> out = new ArrayList<>();
        for (Transaction t : data) {
            double risk = score(t);
            if (risk >= threshold) out.add(new Alert(t, risk, risk * t.amount()));
        }
        // List.sort is stable, so equal alerts keep their input order.
        out.sort(Comparator.comparingDouble(Alert::expectedLoss).thenComparingDouble(Alert::risk).reversed());
        return out;
    }

    /** How much one feature pushed the score up (positive) or down (negative), in log-odds. */
    public record Contribution(String feature, double logOdds) { }

    /**
     * Log-odds of fraud for a purchase whose every signal sits at the training average, which is
     * where the contributions from {@link #explain} start. Adding them all to this baseline gives
     * the transaction's own log-odds, so {@code score(t)} is the sigmoid of that sum.
     */
    public double baselineLogOdds() {
        requireTrained("read the baseline of");
        return model.bias();
    }

    /** {@link #baselineLogOdds()} as a probability: the risk of a typical purchase. */
    public double baselineRisk() {
        return LogisticRegression.sigmoid(baselineLogOdds());
    }

    /**
     * Breaks a score down into each feature's contribution, biggest effect first. Each one is
     * measured against the average training purchase, so together with {@link #baselineLogOdds()}
     * they add up to the transaction's log-odds of fraud.
     */
    public List<Contribution> explain(Transaction t) {
        requireTrained("explain a score from");
        double[] x = scaler.transform(t.features());
        double[] w = model.weights();
        List<Contribution> out = new ArrayList<>();
        for (int j = 0; j < w.length; j++) out.add(new Contribution(Transaction.FEATURES[j], w[j] * x[j]));
        out.sort(Comparator.comparingDouble((Contribution c) -> Math.abs(c.logOdds())).reversed());
        return out;
    }

    /** How much average precision drops when one feature is shuffled; bigger means the model relies on it more. */
    public record Importance(String feature, double drop) { }

    /**
     * Permutation importance on a held-out set: each feature in turn is shuffled across the
     * transactions, breaking its link with the label, and the drop in average precision is
     * averaged over {@code repeats} shuffles. Unlike the raw weights, this shows how much each
     * signal matters for ranking fraud on data the model hasn't seen. A drop near zero means the
     * model barely uses that feature. Results are sorted, most important first.
     *
     * @throws IllegalArgumentException if {@code repeats} is less than 1 or the set is empty or
     *         lacks fraud or genuine purchases
     */
    public List<Importance> permutationImportance(List<Transaction> data, int repeats, long seed) {
        requireTrained("measure feature importance for");
        if (repeats < 1) throw new IllegalArgumentException("repeats must be at least 1, got " + repeats);
        requireBothClasses(data, "Data for feature importance");
        double[][] x = features(data);
        boolean[] y = labels(data);
        double base = Metrics.averagePrecision(scoreRows(x), y);
        Random r = new Random(seed);
        int[] order = new int[x.length];
        List<Importance> out = new ArrayList<>();
        for (int j = 0; j < Transaction.FEATURES.length; j++) {
            double total = 0;
            for (int rep = 0; rep < repeats; rep++) {
                for (int i = 0; i < order.length; i++) order[i] = i;
                for (int i = order.length - 1; i > 0; i--) {
                    int k = r.nextInt(i + 1);
                    int t = order[i]; order[i] = order[k]; order[k] = t;
                }
                double[][] shuffled = new double[x.length][];
                for (int i = 0; i < x.length; i++) {
                    shuffled[i] = x[i].clone();
                    shuffled[i][j] = x[order[i]][j];
                }
                total += base - Metrics.averagePrecision(scoreRows(shuffled), y);
            }
            out.add(new Importance(Transaction.FEATURES[j], total / repeats));
        }
        out.sort(Comparator.comparingDouble(Importance::drop).reversed());
        return out;
    }

    /** Population stability index of one input signal between a reference set and recent traffic. */
    public record Drift(String feature, double psi) { }

    /**
     * Compares each input signal of {@code recent} with {@code reference} using the population
     * stability index, biggest shift first. A drifting score says something has changed; this says
     * which signal moved, for example amounts growing or more purchases being made online. Labels
     * and a trained model aren't needed, and the usual reading applies to each signal: below 0.1
     * stable, 0.1 to 0.25 worth a look, above 0.25 a real shift. A signal with at most {@code bins}
     * distinct values in the reference, such as night time or online, gets one group per value, so
     * even a rare value that becomes common shows up, and values the reference never took get
     * groups of their own, so a signal that was constant in the reference can still drift; the
     * others are cut at the reference quantiles.
     *
     * @throws IllegalArgumentException if either set is empty or {@code bins} is less than 2
     */
    public static List<Drift> featureDrift(List<Transaction> reference, List<Transaction> recent, int bins) {
        if (reference == null || reference.isEmpty()) throw new IllegalArgumentException("Reference transactions are empty");
        if (recent == null || recent.isEmpty()) throw new IllegalArgumentException("Recent transactions are empty");
        if (bins < 2) throw new IllegalArgumentException("need at least two bins, got " + bins);
        double[][] ref = features(reference);
        double[][] now = features(recent);
        List<Drift> out = new ArrayList<>();
        for (int j = 0; j < Transaction.FEATURES.length; j++) {
            double[] r = column(ref, j), a = column(now, j);
            double[] levels = Arrays.stream(r).distinct().sorted().toArray();
            // A yes/no signal that is rare in the reference (say 5% online) has no quantile cut
            // between its two values, so it would never show drift. Give each value its own group.
            double psi = levels.length <= bins
                    ? Metrics.populationStabilityIndex(r, a, levelCuts(levels))
                    : Metrics.populationStabilityIndex(r, a, bins);
            out.add(new Drift(Transaction.FEATURES[j], psi));
        }
        out.sort(Comparator.comparingDouble(Drift::psi).reversed());
        return out;
    }

    /**
     * Cut points that give each reference level its own group, plus a group for the values below,
     * between and above them. The reference never lands in those extra groups, so recent values it
     * never took (a signal that was always 0, or bursts bigger than any seen before) count as a
     * shift instead of being lumped in with the nearest familiar value.
     */
    static double[] levelCuts(double[] levels) {
        double[] cuts = new double[2 * levels.length];
        int k = 0;
        for (int i = 0; i < levels.length; i++) {
            cuts[k++] = levels[i];
            double above = Math.nextUp(levels[i]);
            // Adjacent doubles leave no room for anything in between.
            if (i + 1 == levels.length || above < levels[i + 1]) cuts[k++] = above;
        }
        return Arrays.copyOf(cuts, k);
    }

    private static double[] column(double[][] x, int j) {
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) out[i] = x[i][j];
        return out;
    }

    private double[] scoreRows(double[][] x) {
        double[] s = new double[x.length];
        for (int i = 0; i < x.length; i++) s[i] = scoreFeatures(x[i]);
        return s;
    }

    public double threshold() {
        return threshold;
    }

    public double[] weights() {
        requireTrained("read the weights of");
        return model.weights();
    }

    /**
     * The training objective after each epoch (see {@link LogisticRegression#lossHistory()}), to
     * check that training has converged. Empty for a detector loaded from a file, since the history
     * isn't saved with the model.
     */
    public double[] trainingLoss() {
        requireTrained("read the training loss of");
        return model.lossHistory();
    }

    /**
     * Validation log loss after each epoch for a detector trained with
     * {@link #train(List, List, long)}; empty otherwise, including after {@link #load}.
     */
    public double[] validationLoss() {
        requireTrained("read the validation loss of");
        return model.validationLossHistory();
    }

    /**
     * The epoch whose weights were kept: the one with the lowest validation loss when trained with
     * early stopping, otherwise the last of the 40. 0 for a detector loaded from a file.
     */
    public int bestEpoch() {
        requireTrained("read the best epoch of");
        return model.bestEpoch();
    }

    static double[][] features(List<Transaction> data) {
        return data.stream().map(Transaction::features).toArray(double[][]::new);
    }

    static boolean[] labels(List<Transaction> data) {
        boolean[] y = new boolean[data.size()];
        for (int i = 0; i < y.length; i++) y[i] = data.get(i).fraud();
        return y;
    }

    /** Each transaction's amount, which is what a missed fraud loses. */
    static double[] amounts(List<Transaction> data) {
        return data.stream().mapToDouble(Transaction::amount).toArray();
    }
}
