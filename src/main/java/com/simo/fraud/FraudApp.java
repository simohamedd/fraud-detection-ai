package com.simo.fraud;

import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * Trains the fraud model on synthetic data and reports how well it does. Run with: mvn -q compile exec:java
 *
 * <p>With the arguments {@code score [--top N] <model file> <csv file>} it instead loads a saved
 * model and prints the transactions in the CSV that it flags, in review order; {@code --top N}
 * lists only the first N of them, and {@code --out alerts.csv} also writes every alert to a CSV.
 *
 * <p>With {@code train <labelled csv> <model file>} it trains a model on your own labelled
 * transactions and saves it for the {@code score} command.
 */
public class FraudApp {

    public static void main(String[] args) throws IOException {
        if (args.length > 0 && args[0].equals("train")) {
            if (args.length != 3) {
                System.err.println("Usage: train <labelled csv> <model file>");
                System.exit(2);
            }
            try {
                train(Path.of(args[1]), Path.of(args[2]), 7, System.out);
            } catch (IOException e) {
                System.err.println("Can't train on " + args[1] + ": " + e.getMessage());
                System.exit(1);
            }
            return;
        }
        if (args.length > 0 && args[0].equals("score")) {
            List<String> rest = List.of(args).subList(1, args.length);
            int top = Integer.MAX_VALUE;
            Path out = null;
            while (rest.size() >= 2 && (rest.get(0).equals("--top") || rest.get(0).equals("--out"))) {
                if (rest.get(0).equals("--top")) {
                    top = parseTop(rest.get(1));
                    if (top < 1) {
                        System.err.println("--top needs a whole number of 1 or more, got '" + rest.get(1) + "'");
                        System.exit(2);
                    }
                } else {
                    out = Path.of(rest.get(1));
                }
                rest = rest.subList(2, rest.size());
            }
            if (rest.size() != 2) {
                System.err.println("Usage: score [--top N] [--out alerts.csv] <model file> <csv file>");
                System.exit(2);
            }
            try {
                score(Path.of(rest.get(0)), Path.of(rest.get(1)), top, out, System.out);
            } catch (IOException e) {
                System.err.println("Can't score " + rest.get(1) + ": " + e.getMessage());
                System.exit(1);
            }
            return;
        }
        List<Transaction> all = SyntheticData.generate(30_000, 7);
        List<Transaction> train = all.subList(0, 18_000);
        List<Transaction> validation = all.subList(18_000, 24_000);
        List<Transaction> test = all.subList(24_000, 30_000);

        FraudDetector detector = FraudDetector.train(train, 7);
        detector.calibrate(validation);

        double[] scores = detector.scores(test);
        boolean[] y = FraudDetector.labels(test);
        Metrics.Confusion c = Metrics.confusion(scores, y, detector.threshold());

        System.out.printf("Trained on %,d transactions, tested on %,d unseen ones%n", train.size(), test.size());
        double[] loss = detector.trainingLoss();
        int last = loss.length - 1;
        System.out.printf("Training    loss %.4f after epoch 1, %.4f after epoch %d (changed by %.5f over the last 5 epochs)%n",
                loss[0], loss[last], loss.length, loss[last] - loss[Math.max(0, last - 5)]);
        FraudDetector early = FraudDetector.train(train, validation, 7);
        System.out.printf("Early stop  validation loss was lowest after epoch %d, so training stopped at epoch %d and kept those weights%n",
                early.bestEpoch(), early.validationLoss().length);
        Bootstrap.Interval auc = Bootstrap.interval(scores, y, Metrics::rocAuc, 1_000, 0.95, 7);
        Bootstrap.Interval ap = Bootstrap.interval(scores, y, Metrics::averagePrecision, 1_000, 0.95, 7);
        System.out.printf("ROC AUC     %.3f  (95%% interval %.3f-%.3f)%n", auc.estimate(), auc.lower(), auc.upper());
        System.out.printf("Avg prec.   %.3f  (95%% interval %.3f-%.3f; area under precision-recall, a random model gets about %.3f)%n",
                ap.estimate(), ap.lower(), ap.upper(), (double) (c.truePositives() + c.falseNegatives()) / y.length);
        Bootstrap.Interval gap = Bootstrap.difference(early.scores(test), scores, y, Metrics::averagePrecision, 1_000, 0.95, 7);
        System.out.printf("Early stop  vs 40 epochs: average precision %+.3f (95%% interval %+.3f to %+.3f, %s)%n",
                gap.estimate(), gap.lower(), gap.upper(), gap.contains(0) ? "no real difference" : "a real difference");
        double fraudRate = (double) (c.truePositives() + c.falseNegatives()) / y.length;
        double baseline = -(fraudRate * Math.log(fraudRate) + (1 - fraudRate) * Math.log(1 - fraudRate));
        System.out.printf("Log loss    %.3f  (how honest the probabilities are; always guessing the fraud rate gets %.3f)%n",
                Metrics.logLoss(scores, y), baseline);
        System.out.printf("Calib. err  %.4f  (average gap between predicted and actual fraud rate)%n",
                Metrics.expectedCalibrationError(scores, y, 10));
        System.out.printf("Threshold   %.2f%n", detector.threshold());
        System.out.printf("Precision   %.1f%%  (of transactions flagged, how many were fraud)%n", 100 * c.precision());
        double f1Threshold = detector.threshold();
        Bootstrap.Interval recall = Bootstrap.interval(scores, y, (s, l) -> Metrics.confusion(s, l, f1Threshold).recall(), 1_000, 0.95, 7);
        System.out.printf("Recall      %.1f%%  (of all fraud, how much was caught; 95%% interval %.1f%%-%.1f%%)%n",
                100 * recall.estimate(), 100 * recall.lower(), 100 * recall.upper());
        System.out.printf("MCC         %.3f  (correlation between flags and fraud: 0 is chance, 1 is perfect; approving everything gets 0)%n", c.mcc());
        System.out.printf("Confusion   caught %d, missed %d, false alarms %d, correctly passed %d%n",
                c.truePositives(), c.falseNegatives(), c.falsePositives(), c.trueNegatives());

        double t95 = Metrics.thresholdForRecall(detector.scores(validation), FraudDetector.labels(validation), 0.95);
        Metrics.Confusion c95 = Metrics.confusion(scores, y, t95);
        System.out.printf("Recall target  catching 95%% of validation fraud needs threshold %.2f: on test, recall %.1f%%, precision %.1f%%, false alarms %d%n",
                t95, 100 * c95.recall(), 100 * c95.precision(), c95.falsePositives());

        double p80 = Metrics.thresholdForPrecision(detector.scores(validation), FraudDetector.labels(validation), 0.8);
        Metrics.Confusion c80 = Metrics.confusion(scores, y, p80);
        System.out.printf("Precision target keeping 80%% of validation alerts real fraud needs threshold %.2f: on test, precision %.1f%%, recall %.1f%%, false alarms %d%n",
                p80, 100 * c80.precision(), 100 * c80.recall(), c80.falsePositives());

        double review = 5;
        double[] amounts = FraudDetector.amounts(test);
        double tCost = Metrics.minCostThreshold(detector.scores(validation), FraudDetector.labels(validation),
                FraudDetector.amounts(validation), review);
        Metrics.Confusion cc = Metrics.confusion(scores, y, tCost);
        System.out.printf("Cost target    with £%.0f per false alarm and fraud lost at face value, threshold %.2f: on test, fraud missed %d, false alarms %d, total cost £%,.0f (F1 threshold: £%,.0f)%n",
                review, tCost, cc.falseNegatives(), cc.falsePositives(),
                Metrics.cost(scores, y, amounts, review, tCost), Metrics.cost(scores, y, amounts, review, detector.threshold()));

        double budget = 0.05;
        double tBudget = Metrics.thresholdForAlertRate(detector.scores(validation), budget);
        Metrics.Confusion cb = Metrics.confusion(scores, y, tBudget);
        int alerts = cb.truePositives() + cb.falsePositives();
        System.out.printf("Alert budget   reviewing at most %.0f%% of purchases needs threshold %.3f: on test, %d alerts (%.2f%%), recall %.1f%%, precision %.1f%%%n",
                100 * budget, tBudget, alerts, 100.0 * alerts / y.length, 100 * cb.recall(), 100 * cb.precision());

        List<FraudDetector.Alert> queue = detector.reviewQueue(test);
        List<FraudDetector.Alert> byRisk = queue.stream()
                .sorted(java.util.Comparator.comparingDouble(FraudDetector.Alert::risk).reversed()).toList();
        System.out.printf("Review queue   %d alerts on test; the first 25 by expected loss hold £%,.0f of fraud, the first 25 by risk alone £%,.0f%n",
                queue.size(), fraudValue(queue, 25), fraudValue(byRisk, 25));

        double psi = Metrics.populationStabilityIndex(detector.scores(validation), scores, 10);
        List<Transaction> shifted = test.stream()
                .map(t -> new Transaction(t.amount() * 3, t.hourOfDay(), t.distanceFromHomeKm(), t.merchantRisk(),
                        t.online(), t.txLastHour(), t.fraud()))
                .toList();
        double psiShifted = Metrics.populationStabilityIndex(detector.scores(validation), detector.scores(shifted), 10);
        System.out.printf("Score drift    PSI of test scores against validation %.3f (below 0.1 is stable); if every amount tripled it would be %.3f%n",
                psi, psiShifted);
        FraudDetector.Drift moved = FraudDetector.featureDrift(validation, shifted, 10).get(0);
        System.out.printf("               the signal that moved most in that case: %s (PSI %.3f)%n", moved.feature(), moved.psi());

        System.out.println("\nWhat the model learned (weights on scaled features, higher = more suspicious):");
        double[] w = detector.weights();
        for (int j = 0; j < w.length; j++) System.out.printf("  %-15s %+.2f%n", Transaction.FEATURES[j], w[j]);

        System.out.println("\nWhat it relies on (drop in average precision on test when the signal is shuffled):");
        for (FraudDetector.Importance imp : detector.permutationImportance(test, 5, 7)) {
            System.out.printf("  %-15s %.3f%n", imp.feature(), imp.drop());
        }

        Path saved = Path.of("fraud-model.properties");
        detector.save(saved);
        detector = FraudDetector.load(saved);
        System.out.println("\nDo the risk percentages hold up? Test purchases grouped by predicted risk:");
        System.out.println("  risk range    purchases  predicted  actually fraud");
        for (Metrics.CalibrationBin b : Metrics.calibrationTable(scores, y, 10)) {
            System.out.printf("  %3.0f%% - %3.0f%%  %9d  %8.1f%%  %13.1f%%%n",
                    100 * b.lower(), 100 * b.upper(), b.count(), 100 * b.meanPredicted(), 100 * b.observedRate());
        }
        System.out.println("\nSaved the model to " + saved + " and loaded it back.");

        System.out.printf("%nScoring two new purchases (a typical purchase starts at %.3f%% risk):%n", 100 * detector.baselineRisk());
        show(detector, new Transaction(18.40, 13, 3, 0.15, false, 0, false), "£18.40 lunch near home");
        show(detector, new Transaction(940.00, 3, 820, 0.8, true, 4, false), "£940 online at 3am, 820 km away");
    }

    /**
     * Loads the model saved at {@code modelFile}, scores every transaction in {@code csvFile} and
     * prints a summary followed by the flagged ones, highest expected loss first. Each flagged line
     * gives the transaction's line in the file (the header is line 1, as in error messages and a
     * spreadsheet's row numbers), its amount, risk, expected loss and the signal that raised its
     * risk the most. If the file has a {@code fraud} column, the summary also says how many of the
     * known frauds were caught and how many alerts were false alarms.
     *
     * @throws IOException if either file can't be read, the model is damaged or a CSV row is invalid
     */
    static void score(Path modelFile, Path csvFile, PrintStream out) throws IOException {
        score(modelFile, csvFile, Integer.MAX_VALUE, out);
    }

    /**
     * Like {@link #score(Path, Path, PrintStream)}, but lists only the first {@code top} alerts of
     * the review queue and then says how many were left out. The summary still counts every alert.
     *
     * @throws IllegalArgumentException if {@code top} is less than 1
     */
    static void score(Path modelFile, Path csvFile, int top, PrintStream out) throws IOException {
        score(modelFile, csvFile, top, null, out);
    }

    /**
     * Like {@link #score(Path, Path, int, PrintStream)}, and if {@code alertsFile} isn't null, also
     * writes every alert (not just the first {@code top}) to it as a CSV in review-queue order, with
     * the columns {@code line, amount, risk, expected_loss, main_reason} and, when the input has a
     * {@code fraud} column, {@code fraud}. Numbers are written plainly, with a dot for the decimal
     * point and no thousands separators, so a spreadsheet or another program reads them back as
     * numbers. The file is only written once the input has been read and scored without a problem.
     *
     * @throws IOException if a file can't be read or written, the model is damaged, a CSV row is
     *         invalid, or {@code alertsFile} is the input CSV or the model file, which it would overwrite
     */
    static void score(Path modelFile, Path csvFile, int top, Path alertsFile, PrintStream out) throws IOException {
        if (top < 1) throw new IllegalArgumentException("top must be at least 1, got " + top);
        if (alertsFile != null) {
            if (sameFile(alertsFile, csvFile)) {
                throw new IOException("--out " + alertsFile + " is the file being scored; writing the alerts there would replace it");
            }
            if (sameFile(alertsFile, modelFile)) {
                throw new IOException("--out " + alertsFile + " is the model file; writing the alerts there would replace it");
            }
        }
        FraudDetector detector;
        try {
            detector = FraudDetector.load(modelFile);
        } catch (java.nio.file.NoSuchFileException e) {
            throw new IOException("model file " + modelFile + " not found", e);
        }
        TransactionCsv.Rows rows;
        try {
            rows = TransactionCsv.readRows(csvFile);
        } catch (java.nio.file.NoSuchFileException e) {
            throw new IOException("file " + csvFile + " not found", e);
        }
        List<Transaction> data = rows.transactions();
        Map<Transaction, Integer> lineOf = new IdentityHashMap<>();
        for (int i = 0; i < data.size(); i++) lineOf.put(data.get(i), rows.lines().get(i));

        List<FraudDetector.Alert> queue = detector.reviewQueue(data);
        out.printf("Scored %,d transaction%s from %s: %,d flagged at threshold %.3f (%.1f%%)%n",
                data.size(), data.size() == 1 ? "" : "s", csvFile.getFileName(), queue.size(), detector.threshold(),
                data.isEmpty() ? 0.0 : 100.0 * queue.size() / data.size());
        if (rows.labelled() && !data.isEmpty()) {
            Metrics.Confusion c = Metrics.confusion(detector.scores(data), FraudDetector.labels(data), detector.threshold());
            int known = c.truePositives() + c.falseNegatives();
            if (known == 0) {
                out.printf("The fraud column marks none of them as fraud, so every alert (%,d) is a false alarm%n", queue.size());
            } else {
                out.printf("Of %s, caught %,d (%.1f%%) and missed %,d; false alarms: %,d of %s%n",
                        plural(known, "known fraud"), c.truePositives(), 100 * c.recall(), c.falseNegatives(),
                        c.falsePositives(), plural(queue.size(), "alert"));
            }
        }
        if (alertsFile != null) {
            writeAlerts(alertsFile, detector, queue, lineOf, rows.labelled());
            out.printf("Wrote %s to %s%n", plural(queue.size(), "alert"), alertsFile);
        }
        if (queue.isEmpty()) return;
        out.printf("%n  %5s  %10s  %6s  %13s  %s%n", "line", "amount", "risk", "expected loss", "main reason");
        for (FraudDetector.Alert a : queue.subList(0, Math.min(top, queue.size()))) {
            String reason = mainReason(detector, a.transaction());
            out.printf("  %5d  %,10.2f  %5.1f%%  %,13.2f  %s%n",
                    lineOf.get(a.transaction()), a.transaction().amount(), 100 * a.risk(), a.expectedLoss(), reason);
        }
        if (queue.size() > top) out.printf("  ... and %s not shown%n", plural(queue.size() - top, "more alert"));
    }

    /** Share of each class held out to choose when to stop training and where to put the threshold. */
    static final double HOLD_OUT = 0.25;

    /**
     * Trains a detector on the labelled transactions in {@code csvFile} and saves it to
     * {@code modelFile}. A quarter of the fraud and a quarter of the genuine purchases (at least one
     * of each) are held out, so both parts keep the file's fraud rate. The held-out part decides when
     * training stops and where the F1 threshold goes, and the printed precision, recall and average
     * precision are measured on it. The model is only saved once training has succeeded.
     *
     * @throws IOException if the file can't be read or has a bad row, has no {@code fraud} column,
     *         has fewer than two frauds or genuine purchases to split, or the model can't be saved
     */
    static FraudDetector train(Path csvFile, Path modelFile, long seed, PrintStream out) throws IOException {
        TransactionCsv.Rows rows;
        try {
            rows = TransactionCsv.readRows(csvFile);
        } catch (java.nio.file.NoSuchFileException e) {
            throw new IOException("file " + csvFile + " not found", e);
        }
        if (!rows.labelled()) {
            throw new IOException("it has no fraud column, so there is nothing to learn from");
        }
        List<Transaction> fraud = new ArrayList<>();
        List<Transaction> genuine = new ArrayList<>();
        for (Transaction t : rows.transactions()) (t.fraud() ? fraud : genuine).add(t);
        if (fraud.size() < 2 || genuine.size() < 2) {
            throw new IOException("training needs at least 2 frauds and 2 genuine purchases (one of each to hold out), got "
                    + plural(fraud.size(), "fraud") + " and " + plural(genuine.size(), "genuine purchase"));
        }
        Random random = new Random(seed);
        Collections.shuffle(fraud, random);
        Collections.shuffle(genuine, random);
        int heldFraud = Math.max(1, (int) Math.round(HOLD_OUT * fraud.size()));
        int heldGenuine = Math.max(1, (int) Math.round(HOLD_OUT * genuine.size()));
        List<Transaction> validation = new ArrayList<>(fraud.subList(0, heldFraud));
        validation.addAll(genuine.subList(0, heldGenuine));
        List<Transaction> training = new ArrayList<>(fraud.subList(heldFraud, fraud.size()));
        training.addAll(genuine.subList(heldGenuine, genuine.size()));
        // Mix the classes so mini-batches aren't all fraud at the start.
        Collections.shuffle(training, random);

        FraudDetector detector = FraudDetector.train(training, validation, seed);
        detector.calibrate(validation);

        double[] scores = detector.scores(validation);
        boolean[] y = FraudDetector.labels(validation);
        Metrics.Confusion c = Metrics.confusion(scores, y, detector.threshold());
        out.printf("Read %s from %s, %s (%.1f%%)%n", plural(rows.transactions().size(), "transaction"),
                csvFile.getFileName(), plural(fraud.size(), "fraud"), 100.0 * fraud.size() / rows.transactions().size());
        out.printf("Trained on %,d and held out %,d; training stopped at epoch %d and kept epoch %d%n",
                training.size(), validation.size(), detector.validationLoss().length, detector.bestEpoch());
        out.printf("On the held-out part: average precision %.3f; at threshold %.3f, precision %.1f%% and recall %.1f%% (caught %,d of %,d frauds, %s)%n",
                Metrics.averagePrecision(scores, y), detector.threshold(), 100 * c.precision(), 100 * c.recall(),
                c.truePositives(), heldFraud, plural(c.falsePositives(), "false alarm"));
        try {
            detector.save(modelFile);
        } catch (java.nio.file.NoSuchFileException e) {
            throw new IOException("can't save the model to " + modelFile + ": its folder doesn't exist", e);
        }
        out.printf("Saved the model to %s%n", modelFile);
        return detector;
    }

    /** The signal that raised the transaction's risk the most, or "-" if none raised it. */
    private static String mainReason(FraudDetector detector, Transaction t) {
        return detector.explain(t).stream()
                .filter(c -> c.logOdds() > 0)
                .map(FraudDetector.Contribution::feature)
                .findFirst().orElse("-");
    }

    private static void writeAlerts(Path file, FraudDetector detector, List<FraudDetector.Alert> queue,
                                    Map<Transaction, Integer> lineOf, boolean labelled) throws IOException {
        List<String> lines = new java.util.ArrayList<>(queue.size() + 1);
        lines.add("line,amount,risk,expected_loss,main_reason" + (labelled ? ",fraud" : ""));
        for (FraudDetector.Alert a : queue) {
            Transaction t = a.transaction();
            lines.add(String.format(java.util.Locale.ROOT, "%d,%.2f,%.4f,%.2f,%s%s",
                    lineOf.get(t), t.amount(), a.risk(), a.expectedLoss(), mainReason(detector, t),
                    labelled ? "," + t.fraud() : ""));
        }
        try {
            java.nio.file.Files.write(file, lines, java.nio.charset.StandardCharsets.UTF_8);
        } catch (java.nio.file.NoSuchFileException e) {
            throw new IOException("can't write alerts to " + file + ": its folder doesn't exist", e);
        }
    }

    /**
     * Whether two paths name the same file, following links and differences in spelling such as
     * {@code ./a.csv} and {@code a.csv}. Paths that don't both exist are compared as written, made
     * absolute and normalised.
     */
    static boolean sameFile(Path a, Path b) throws IOException {
        if (java.nio.file.Files.exists(a) && java.nio.file.Files.exists(b)) return java.nio.file.Files.isSameFile(a, b);
        return a.toAbsolutePath().normalize().equals(b.toAbsolutePath().normalize());
    }

    /** The value of {@code --top}, or -1 if it isn't a whole number of 1 or more. */
    static int parseTop(String text) {
        try {
            int n = Integer.parseInt(text.trim());
            return n >= 1 ? n : -1;
        } catch (NumberFormatException e) {
            return -1;
        }
    }

    private static String plural(int n, String word) {
        return String.format("%,d %s%s", n, word, n == 1 ? "" : "s");
    }

    private static double fraudValue(List<FraudDetector.Alert> alerts, int n) {
        return alerts.stream().limit(n).filter(a -> a.transaction().fraud()).mapToDouble(a -> a.transaction().amount()).sum();
    }

    private static void show(FraudDetector d, Transaction t, String label) {
        System.out.printf("  %-34s risk %5.1f%%  -> %s%n", label, 100 * d.score(t), d.isFraud(t) ? "BLOCK and alert" : "approve");
        d.explain(t).stream().limit(3).forEach(c ->
                System.out.printf("      %s %s the risk (%+.2f)%n", c.feature(), c.logOdds() >= 0 ? "raised" : "lowered", c.logOdds()));
    }
}
