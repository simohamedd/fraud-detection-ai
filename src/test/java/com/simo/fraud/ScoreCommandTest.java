package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class ScoreCommandTest {

    private static final String HEADER = "id,amount,hour,distance_km,merchant_risk,online,tx_last_hour\n";

    private static Path savedModel(Path dir) throws IOException {
        List<Transaction> data = SyntheticData.generate(12_000, 3);
        FraudDetector d = FraudDetector.train(data.subList(0, 8_000), 3);
        d.calibrate(data.subList(8_000, 12_000));
        Path model = dir.resolve("model.properties");
        d.save(model);
        return model;
    }

    private static String score(Path model, Path csv) throws IOException {
        ByteArrayOutputStream buf = new ByteArrayOutputStream();
        FraudApp.score(model, csv, new PrintStream(buf, true, StandardCharsets.UTF_8));
        return buf.toString(StandardCharsets.UTF_8);
    }

    @Test
    void printsFlaggedRowsByExpectedLoss(@TempDir Path dir) throws IOException {
        Path model = savedModel(dir);
        Path csv = dir.resolve("purchases.csv");
        Files.writeString(csv, HEADER
                + "a,18.40,13,3,0.15,false,0\n"
                + "b,250,2,600,0.8,true,3\n"
                + "c,12,14,2,0.2,false,0\n"
                + "d,1900,3,820,0.8,true,4\n");
        String out = score(model, csv);
        assertTrue(out.startsWith("Scored 4 transactions from purchases.csv: 2 flagged"), out);
        List<String> rows = out.lines().filter(l -> l.matches("\\s+\\d+\\s.*")).toList();
        assertEquals(2, rows.size(), out);
        // The £1,900 purchase stands to lose more, so it comes first even though both are risky.
        // Line numbers count the header as line 1, as error messages and spreadsheets do.
        assertTrue(rows.get(0).trim().startsWith("5 "), rows.get(0));
        assertTrue(rows.get(0).contains("1,900.00"), rows.get(0));
        assertTrue(rows.get(1).trim().startsWith("3 "), rows.get(1));
        // Without a fraud column there is nothing to check the alerts against.
        assertTrue(out.lines().noneMatch(l -> l.contains("known fraud")), out);
    }

    @Test
    void identicalRowsKeepTheirOwnLineNumbersPastBlankLines(@TempDir Path dir) throws IOException {
        Path model = savedModel(dir);
        Path csv = dir.resolve("purchases.csv");
        String risky = "x,1900,3,820,0.8,true,4\n";
        Files.writeString(csv, HEADER + risky + "\ny,12,14,2,0.2,false,0\n\n" + risky);
        List<String> rows = score(model, csv).lines().filter(l -> l.matches("\\s+\\d+\\s.*")).toList();
        assertEquals(List.of("2", "6"), rows.stream().map(l -> l.trim().split("\\s+")[0]).toList());
    }

    @Test
    void topListsOnlyTheFirstAlertsButCountsThemAll(@TempDir Path dir) throws IOException {
        Path model = savedModel(dir);
        Path csv = dir.resolve("purchases.csv");
        Files.writeString(csv, HEADER
                + "a,250,2,600,0.8,true,3\n"
                + "b,1900,3,820,0.8,true,4\n"
                + "c,12,14,2,0.2,false,0\n"
                + "d,900,1,700,0.8,true,4\n");
        ByteArrayOutputStream buf = new ByteArrayOutputStream();
        FraudApp.score(model, csv, 1, new PrintStream(buf, true, StandardCharsets.UTF_8));
        String out = buf.toString(StandardCharsets.UTF_8);
        assertTrue(out.startsWith("Scored 4 transactions from purchases.csv: 3 flagged"), out);
        List<String> rows = out.lines().filter(l -> l.matches("\\s+\\d+\\s.*")).toList();
        assertEquals(1, rows.size(), out);
        assertTrue(rows.get(0).trim().startsWith("3 "), rows.get(0));
        assertEquals("  ... and 2 more alerts not shown", out.lines().reduce((x, y) -> y).orElseThrow());

        // A limit at or above the number of alerts lists them all, with no note.
        buf.reset();
        FraudApp.score(model, csv, 3, new PrintStream(buf, true, StandardCharsets.UTF_8));
        assertEquals(score(model, csv), buf.toString(StandardCharsets.UTF_8));
        assertThrows(IllegalArgumentException.class,
                () -> FraudApp.score(model, csv, 0, new PrintStream(new ByteArrayOutputStream())));
    }

    @Test
    void topMustBeAPositiveWholeNumber() {
        assertEquals(25, FraudApp.parseTop("25"));
        assertEquals(-1, FraudApp.parseTop("0"));
        assertEquals(-1, FraudApp.parseTop("-3"));
        assertEquals(-1, FraudApp.parseTop("ten"));
        assertEquals(-1, FraudApp.parseTop("2.5"));
    }

    @Test
    void labelledFilesReportCaughtAndMissedFraud(@TempDir Path dir) throws IOException {
        Path model = savedModel(dir);
        Path csv = dir.resolve("confirmed.csv");
        Files.writeString(csv, "amount,hour,distance_km,merchant_risk,online,tx_last_hour,fraud\n"
                + "1900,3,820,0.8,true,4,yes\n"   // fraud, flagged
                + "250,2,600,0.8,true,3,no\n"     // genuine, flagged
                + "12,14,2,0.2,false,0,yes\n"     // fraud the model can't see
                + "18.40,13,3,0.15,false,0,no\n");
        String summary = score(model, csv).lines().skip(1).findFirst().orElseThrow();
        assertEquals("Of 2 known frauds, caught 1 (50.0%) and missed 1; false alarms: 1 of 2 alerts", summary);
    }

    @Test
    void labelledFileWithNoFraudCallsEveryAlertFalse(@TempDir Path dir) throws IOException {
        Path model = savedModel(dir);
        Path csv = dir.resolve("clean.csv");
        Files.writeString(csv, "amount,hour,distance_km,merchant_risk,online,tx_last_hour,fraud\n"
                + "1900,3,820,0.8,true,4,0\n"
                + "12,14,2,0.2,false,0,0\n");
        String summary = score(model, csv).lines().skip(1).findFirst().orElseThrow();
        assertEquals("The fraud column marks none of them as fraud, so every alert (1) is a false alarm", summary);
    }

    @Test
    void reportsNothingFlaggedWithoutATable(@TempDir Path dir) throws IOException {
        Path model = savedModel(dir);
        Path csv = dir.resolve("quiet.csv");
        Files.writeString(csv, HEADER + "a,18.40,13,3,0.15,false,0\n");
        assertEquals("Scored 1 transaction from quiet.csv: 0 flagged", score(model, csv).lines().findFirst().orElseThrow().split(" at ")[0]);
        assertEquals(1, score(model, csv).lines().count());
    }

    @Test
    void missingFilesAndBadRowsAreReportedPlainly(@TempDir Path dir) throws IOException {
        Path model = savedModel(dir);
        Path csv = dir.resolve("bad.csv");
        Files.writeString(csv, HEADER + "a,10,24,1,0.2,no,0\n");
        IOException e = assertThrows(IOException.class, () -> score(model, csv));
        assertTrue(e.getMessage().contains("line 2: hour of day must be 0-23"), e.getMessage());
        e = assertThrows(IOException.class, () -> score(dir.resolve("nope.properties"), csv));
        assertTrue(e.getMessage().contains("model file") && e.getMessage().contains("not found"), e.getMessage());
        e = assertThrows(IOException.class, () -> score(model, dir.resolve("nope.csv")));
        assertTrue(e.getMessage().contains("nope.csv not found"), e.getMessage());
    }

    @Test
    void outWritesEveryAlertToACsvInReviewOrder(@TempDir Path dir) throws IOException {
        Path model = savedModel(dir);
        Path csv = dir.resolve("confirmed.csv");
        Files.writeString(csv, "amount,hour,distance_km,merchant_risk,online,tx_last_hour,fraud\n"
                + "250,2,600,0.8,true,3,no\n"
                + "1900,3,820,0.8,true,4,yes\n"
                + "12,14,2,0.2,false,0,no\n");
        Path alerts = dir.resolve("alerts.csv");
        ByteArrayOutputStream buf = new ByteArrayOutputStream();
        // --top shortens the printed list but the file still gets every alert.
        FraudApp.score(model, csv, 1, alerts, new PrintStream(buf, true, StandardCharsets.UTF_8));
        assertTrue(buf.toString(StandardCharsets.UTF_8).contains("Wrote 2 alerts to " + alerts), buf.toString(StandardCharsets.UTF_8));

        List<String> lines = Files.readAllLines(alerts);
        assertEquals("line,amount,risk,expected_loss,main_reason,fraud", lines.get(0));
        assertEquals(3, lines.size(), lines.toString());
        String[] first = lines.get(1).split(",");
        assertEquals(List.of("3", "1900.00"), List.of(first[0], first[1]));
        assertEquals("true", first[5]);
        assertEquals("2", lines.get(2).split(",")[0]);
        assertEquals("false", lines.get(2).split(",")[5]);
        // Risk and expected loss are plain numbers that agree with each other.
        double risk = Double.parseDouble(first[2]);
        assertTrue(risk > 0 && risk <= 1, first[2]);
        assertEquals(1900 * risk, Double.parseDouble(first[3]), 1900 * 0.0001);
    }

    @Test
    void outLeavesOffTheFraudColumnForUnlabelledFilesAndWritesAHeaderWhenNothingIsFlagged(@TempDir Path dir) throws IOException {
        Path model = savedModel(dir);
        Path csv = dir.resolve("quiet.csv");
        Files.writeString(csv, HEADER + "a,18.40,13,3,0.15,false,0\n");
        Path alerts = dir.resolve("alerts.csv");
        FraudApp.score(model, csv, Integer.MAX_VALUE, alerts, new PrintStream(new ByteArrayOutputStream()));
        assertEquals(List.of("line,amount,risk,expected_loss,main_reason"), Files.readAllLines(alerts));
    }

    @Test
    void outIsNotWrittenWhenTheInputIsBad(@TempDir Path dir) throws IOException {
        Path model = savedModel(dir);
        Path csv = dir.resolve("bad.csv");
        Files.writeString(csv, HEADER + "a,10,24,1,0.2,no,0\n");
        Path alerts = dir.resolve("alerts.csv");
        assertThrows(IOException.class,
                () -> FraudApp.score(model, csv, Integer.MAX_VALUE, alerts, new PrintStream(new ByteArrayOutputStream())));
        assertTrue(Files.notExists(alerts));

        Path good = dir.resolve("good.csv");
        Files.writeString(good, HEADER + "a,18.40,13,3,0.15,false,0\n");
        IOException e = assertThrows(IOException.class, () -> FraudApp.score(model, good, Integer.MAX_VALUE,
                dir.resolve("missing").resolve("alerts.csv"), new PrintStream(new ByteArrayOutputStream())));
        assertTrue(e.getMessage().contains("its folder doesn't exist"), e.getMessage());
    }

    @Test
    void outRefusesToOverwriteTheInputOrTheModel(@TempDir Path dir) throws IOException {
        Path model = savedModel(dir);
        Path csv = dir.resolve("purchases.csv");
        String rows = HEADER + "b,1900,3,820,0.8,true,4\n";
        Files.writeString(csv, rows);
        String modelText = Files.readString(model);
        PrintStream quiet = new PrintStream(new ByteArrayOutputStream());

        // The same file spelled differently is still caught.
        Path sameCsv = dir.resolve(".").resolve("purchases.csv");
        IOException e = assertThrows(IOException.class, () -> FraudApp.score(model, csv, Integer.MAX_VALUE, sameCsv, quiet));
        assertTrue(e.getMessage().contains("is the file being scored"), e.getMessage());
        e = assertThrows(IOException.class, () -> FraudApp.score(model, csv, Integer.MAX_VALUE, model, quiet));
        assertTrue(e.getMessage().contains("is the model file"), e.getMessage());

        // Both files are left exactly as they were.
        assertEquals(rows, Files.readString(csv));
        assertEquals(modelText, Files.readString(model));
    }

    @Test
    void sameFileComparesPathsThatDoNotExistYetAsWritten(@TempDir Path dir) throws IOException {
        assertTrue(FraudApp.sameFile(dir.resolve("a.csv"), dir.resolve("x").resolve("..").resolve("a.csv")));
        assertFalse(FraudApp.sameFile(dir.resolve("a.csv"), dir.resolve("b.csv")));
    }
}
