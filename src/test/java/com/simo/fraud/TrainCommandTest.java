package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class TrainCommandTest {

    private static final String HEADER = "amount,hour,distance_km,merchant_risk,online,tx_last_hour,fraud\n";

    private static Path labelledCsv(Path dir, int n, long seed) throws IOException {
        StringBuilder csv = new StringBuilder(HEADER);
        for (Transaction t : SyntheticData.generate(n, seed)) {
            csv.append(String.format(Locale.ROOT, "%.2f,%d,%.1f,%.3f,%b,%d,%b%n", t.amount(), t.hourOfDay(),
                    t.distanceFromHomeKm(), t.merchantRisk(), t.online(), t.txLastHour(), t.fraud()));
        }
        Path file = dir.resolve("history.csv");
        Files.writeString(file, csv);
        return file;
    }

    private static String train(Path csv, Path model) throws IOException {
        ByteArrayOutputStream buf = new ByteArrayOutputStream();
        FraudApp.train(csv, model, 7, new PrintStream(buf, true, StandardCharsets.UTF_8));
        return buf.toString(StandardCharsets.UTF_8);
    }

    @Test
    void trainsOnALabelledFileAndSavesAModelThatScoresNewData(@TempDir Path dir) throws IOException {
        Path csv = labelledCsv(dir, 8_000, 11);
        Path model = dir.resolve("model.properties");
        String out = train(csv, model);
        assertTrue(out.startsWith("Read 8,000 transactions from history.csv"), out);
        assertTrue(out.contains("Trained on 6,000 and held out 2,000"), out);
        assertTrue(out.contains("Saved the model to " + model), out);

        FraudDetector loaded = FraudDetector.load(model);
        List<Transaction> fresh = SyntheticData.generate(6_000, 12);
        assertTrue(Metrics.averagePrecision(loaded.scores(fresh), FraudDetector.labels(fresh)) > 0.5, out);
        // The saved threshold is the one chosen on the held-out part, not the default.
        assertTrue(out.contains(String.format(Locale.ROOT, "at threshold %.3f", loaded.threshold())), out);
    }

    @Test
    void theHeldOutPartKeepsTheFileFraudRate(@TempDir Path dir) throws IOException {
        Path csv = dir.resolve("small.csv");
        StringBuilder rows = new StringBuilder(HEADER);
        for (int i = 0; i < 8; i++) rows.append("1500,3,800,0.9,true,4,yes\n");
        for (int i = 0; i < 40; i++) rows.append("20,13,3,0.1,false,0,no\n");
        Files.writeString(csv, rows);
        String out = train(csv, dir.resolve("model.properties"));
        // A quarter of each class: 2 of the 8 frauds and 10 of the 40 genuine purchases.
        assertTrue(out.contains("Trained on 36 and held out 12"), out);
        assertTrue(out.contains("of 2 frauds"), out);
    }

    @Test
    void refusesFilesItCannotLearnFrom(@TempDir Path dir) throws IOException {
        Path model = dir.resolve("model.properties");
        Path unlabelled = dir.resolve("unlabelled.csv");
        Files.writeString(unlabelled, "amount,hour,distance_km,merchant_risk,online,tx_last_hour\n20,13,3,0.1,false,0\n");
        IOException e = assertThrows(IOException.class, () -> train(unlabelled, model));
        assertTrue(e.getMessage().contains("no fraud column"), e.getMessage());

        Path oneFraud = dir.resolve("one-fraud.csv");
        Files.writeString(oneFraud, HEADER + "1500,3,800,0.9,true,4,yes\n20,13,3,0.1,false,0,no\n30,12,5,0.1,false,0,no\n");
        e = assertThrows(IOException.class, () -> train(oneFraud, model));
        assertEquals("training needs at least 2 frauds and 2 genuine purchases (one of each to hold out), got 1 fraud and 2 genuine purchases",
                e.getMessage());

        e = assertThrows(IOException.class, () -> train(dir.resolve("nope.csv"), model));
        assertTrue(e.getMessage().contains("nope.csv not found"), e.getMessage());
        // Nothing is saved when training can't go ahead.
        assertTrue(Files.notExists(model));
    }

    @Test
    void aMissingOutputFolderIsReportedPlainly(@TempDir Path dir) throws IOException {
        Path csv = labelledCsv(dir, 2_000, 5);
        IOException e = assertThrows(IOException.class, () -> train(csv, dir.resolve("missing").resolve("model.properties")));
        assertTrue(e.getMessage().contains("its folder doesn't exist"), e.getMessage());
    }
}
