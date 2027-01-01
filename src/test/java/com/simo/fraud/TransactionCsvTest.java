package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class TransactionCsvTest {

    private static List<Transaction> read(String csv) throws IOException {
        return TransactionCsv.read(new StringReader(csv));
    }

    private static void assertRejected(String csv, String message) {
        IOException e = assertThrows(IOException.class, () -> read(csv));
        assertTrue(e.getMessage().contains(message), e.getMessage());
    }

    @Test
    void readsLabelledRows() throws IOException {
        List<Transaction> t = read("""
                amount,hour,distance_km,merchant_risk,online,tx_last_hour,fraud
                18.40,13,3,0.15,false,0,false
                940,3,820,0.8,yes,4,1
                """);
        assertEquals(List.of(
                new Transaction(18.40, 13, 3, 0.15, false, 0, false),
                new Transaction(940, 3, 820, 0.8, true, 4, true)), t);
    }

    @Test
    void columnsCanComeInAnyOrderWithExtrasAndNoLabel() throws IOException {
        List<Transaction> t = read("""
                ID,Online,Amount,TX_LAST_HOUR,Hour,Merchant_Risk,Distance_KM
                a1, 0 , 25.5 ,2,22,0.3,12

                a2,1,7,0,9,0.1,0
                """);
        assertEquals(2, t.size());
        assertEquals(new Transaction(25.5, 22, 12, 0.3, false, 2, false), t.get(0));
        assertEquals(new Transaction(7, 9, 0, 0.1, true, 0, false), t.get(1));
    }

    @Test
    void readRowsGivesFileLinesAndWhetherThereAreLabels() throws IOException {
        TransactionCsv.Rows rows = TransactionCsv.readRows(new StringReader("""
                amount,hour,distance_km,merchant_risk,online,tx_last_hour

                25,22,12,0.3,0,2
                7,9,0,0.1,1,0
                """));
        assertEquals(2, rows.transactions().size());
        assertEquals(List.of(3, 4), rows.lines());
        assertFalse(rows.labelled());
        assertTrue(TransactionCsv.readRows(new StringReader(
                "amount,hour,distance_km,merchant_risk,online,tx_last_hour,fraud\n")).labelled());
    }

    @Test
    void headerProblemsAreNamed() {
        assertRejected("", "empty");
        assertRejected("amount,hour,distance_km,merchant_risk,online\n", "missing column 'tx_last_hour'");
        assertRejected("amount,amount,hour,distance_km,merchant_risk,online,tx_last_hour\n", "'amount' appears twice");
    }

    @Test
    void badRowsGiveLineAndColumn() {
        String header = "amount,hour,distance_km,merchant_risk,online,tx_last_hour\n";
        assertRejected(header + "10,12,1,0.2,no,0\n10,12,1,0.2,no\n", "line 3: expected 6 values, got 5");
        assertRejected(header + "ten,12,1,0.2,no,0\n", "line 2: amount should be a number, got 'ten'");
        assertRejected(header + "10,12.5,1,0.2,no,0\n", "line 2: hour should be a whole number");
        assertRejected(header + "10,12,1,0.2,maybe,0\n", "line 2: online should be true/false");
        // Values Transaction itself refuses are reported with the line they came from.
        assertRejected(header + "-50,12,1,0.2,no,0\n", "line 2: amount must be zero or more");
        assertRejected(header + "10,24,1,0.2,no,0\n", "line 2: hour of day must be 0-23");
    }

    @Test
    void readsTheHourFromClockTimes() throws IOException {
        List<Transaction> t = read("""
                amount,hour,distance_km,merchant_risk,online,tx_last_hour
                18.40,13:45,3,0.15,false,0
                940,03:05:12,820,0.8,yes,4
                12,0:00,2,0.2,no,0
                30,23:59:59,5,0.3,no,1
                """);
        assertEquals(List.of(13, 3, 0, 23), t.stream().map(Transaction::hourOfDay).toList());
    }

    @Test
    void rejectsClockTimesThatCantHappen() {
        String header = "amount,hour,distance_km,merchant_risk,online,tx_last_hour\n";
        assertRejected(header + "10,13:75,1,0.2,no,0\n", "line 2: hour should be a whole number or a 24-hour time like 13:45, got '13:75'");
        assertRejected(header + "10,1:5,1,0.2,no,0\n", "got '1:5'");
        assertRejected(header + "10,12:30:60,1,0.2,no,0\n", "got '12:30:60'");
        assertRejected(header + "10,2pm,1,0.2,no,0\n", "got '2pm'");
        // The hour itself still has to be 0-23, with the same message as a bare hour.
        assertRejected(header + "10,24:00,1,0.2,no,0\n", "line 2: hour of day must be 0-23, got 24");
    }

    @Test
    void readsQuotedFieldsWithCommasAndEscapedQuotes() throws IOException {
        List<Transaction> t = read("""
                "merchant","amount","hour","distance_km","merchant_risk","online","tx_last_hour","fraud"
                "Smith, Jones & Co","1250.00","13","3","0.15","false","0","false"
                "The ""Corner"" Shop", "18.40" ,9,0,0.1,"yes",1,no
                "",7,9,0,0.1,1,0,0
                """);
        assertEquals(List.of(
                new Transaction(1250, 13, 3, 0.15, false, 0, false),
                new Transaction(18.40, 9, 0, 0.1, true, 1, false),
                new Transaction(7, 9, 0, 0.1, true, 0, false)), t);
    }

    @Test
    void readsAmountsWithThousandsSeparators() throws IOException {
        List<Transaction> t = read("""
                amount,hour,distance_km,merchant_risk,online,tx_last_hour
                "1,250.00",13,"12,400",0.15,no,0
                "12,345,678",13,3,.5,no,0
                +7.,13,1.5e2,0.1,no,0
                """);
        assertEquals(List.of(
                new Transaction(1250, 13, 12_400, 0.15, false, 0, false),
                new Transaction(12_345_678, 13, 3, 0.5, false, 0, false),
                new Transaction(7, 13, 150, 0.1, false, 0, false)), t);
    }

    @Test
    void numbersOnlyJavaWouldAcceptAreRejected() {
        String header = "amount,hour,distance_km,merchant_risk,online,tx_last_hour\n";
        assertRejected(header + "12f,12,1,0.2,no,0\n", "line 2: amount should be a number, got '12f'");
        assertRejected(header + "12d,12,1,0.2,no,0\n", "amount should be a number, got '12d'");
        assertRejected(header + "0x1p4,12,1,0.2,no,0\n", "amount should be a number, got '0x1p4'");
        assertRejected(header + "10,12,1,NaN,no,0\n", "merchant_risk should be a number, got 'NaN'");
        assertRejected(header + "Infinity,12,1,0.2,no,0\n", "amount should be a number, got 'Infinity'");
        // Separators have to be in groups of three, as an export writes them.
        assertRejected(header + "\"1,25.00\",12,1,0.2,no,0\n", "amount should be a number, got '1,25.00'");
        assertRejected(header + "\"1250,000\",12,1,0.2,no,0\n", "amount should be a number, got '1250,000'");
        assertRejected(header + "\"1,250.000,1\",12,1,0.2,no,0\n", "amount should be a number");
        assertRejected(header + "\"\",12,1,0.2,no,0\n", "amount should be a number, got ''");
    }

    @Test
    void readsSemicolonFilesWithDecimalCommas() throws IOException {
        List<Transaction> t = read("""
                id;Amount;hour;distance_km;merchant_risk;online;tx_last_hour;fraud
                1;18,40;13;3;0,15;false;0;no
                2;"1.250,00";3;820,5;0,8;yes;4;1
                """);
        assertEquals(List.of(
                new Transaction(18.40, 13, 3, 0.15, false, 0, false),
                new Transaction(1250, 3, 820.5, 0.8, true, 4, true)), t);
        // Thousands dots don't need quoting here, and a quoted field may hold semicolons.
        assertEquals(List.of(new Transaction(12500.75, 2, 1, 0.5, true, 0, false)),
                read("note;amount;hour;distance_km;merchant_risk;online;tx_last_hour\n\"a; b\";12.500,75;2;1;,5;1;0\n"));
    }

    @Test
    void semicolonFilesRejectDotDecimals() {
        // In a decimal-comma file 18.40 is neither a decimal nor a correctly grouped thousand.
        assertRejected("amount;hour;distance_km;merchant_risk;online;tx_last_hour\n18.40;13;3;0,15;false;0\n",
                "line 2: amount should be a number with a decimal comma, got '18.40'");
        assertRejected("amount;hour;distance_km;merchant_risk;online;tx_last_hour\n18,40;13;3;0,15;false\n",
                "line 2: expected 6 values, got 5");
    }

    @Test
    void aSemicolonInsideACommaFileIsJustText() throws IOException {
        List<Transaction> t = read("note,amount,hour,distance_km,merchant_risk,online,tx_last_hour\na;b,18.40,13,3,0.15,false,0\n");
        assertEquals(List.of(new Transaction(18.40, 13, 3, 0.15, false, 0, false)), t);
    }

    @Test
    void splitKeepsEmptyFieldsAndUnquotedText() throws IOException {
        assertArrayEquals(new String[] {"a", "", "b c", ""}, TransactionCsv.split("a,,b c,", 1));
        assertArrayEquals(new String[] {"x,y", "say \"hi\"", ""}, TransactionCsv.split("\"x,y\",\"say \"\"hi\"\"\",\"\"", 1));
        assertArrayEquals(new String[] {""}, TransactionCsv.split("", 1));
    }

    @Test
    void badQuotingIsReportedWithItsLine() {
        String header = "amount,hour,distance_km,merchant_risk,online,tx_last_hour\n";
        assertRejected(header + "\"10,12,1,0.2,no,0\n", "line 2: quoted value in column 1 is never closed");
        assertRejected(header + "10,\"12\"x,1,0.2,no,0\n", "line 2: unexpected text after the closing quote in column 2");
    }

    @Test
    void readsAFileWithAByteOrderMarkAndScoresIt(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("transactions.csv");
        Files.writeString(file, "\uFEFFamount,hour,distance_km,merchant_risk,online,tx_last_hour,fraud\n"
                + "940,3,820,0.8,true,4,true\n", StandardCharsets.UTF_8);
        List<Transaction> t = TransactionCsv.read(file);
        assertEquals(1, t.size());
        FraudDetector d = FraudDetector.train(SyntheticData.generate(4_000, 2), 2);
        assertFalse(Double.isNaN(d.score(t.get(0))));
    }
}
