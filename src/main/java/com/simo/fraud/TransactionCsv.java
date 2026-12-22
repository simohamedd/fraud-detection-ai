package com.simo.fraud;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Reads transactions from a CSV file, so the detector can be trained on or score real exported
 * data rather than {@link SyntheticData}.
 *
 * <p>The first line is a header naming the columns, in any order and any case:
 * {@code amount, hour, distance_km, merchant_risk, online, tx_last_hour} and, optionally,
 * {@code fraud}. Without a {@code fraud} column every transaction is read as genuine, which is
 * fine for scoring unlabelled traffic but not for training. Extra columns (an id, a timestamp)
 * are ignored. {@code online} and {@code fraud} accept true/false, yes/no or 1/0. Blank lines
 * are skipped. Values are split on commas, so fields can't contain quoted commas.
 */
public final class TransactionCsv {

    private static final String[] REQUIRED = {"amount", "hour", "distance_km", "merchant_risk", "online", "tx_last_hour"};

    private TransactionCsv() {
    }

    /** @throws IOException if the file can't be read or a line is malformed (the message gives the line and column) */
    public static List<Transaction> read(Path file) throws IOException {
        try (Reader r = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            return read(r);
        }
    }

    /** @throws IOException if the input can't be read or a line is malformed (the message gives the line and column) */
    public static List<Transaction> read(Reader input) throws IOException {
        BufferedReader in = new BufferedReader(input);
        String header = in.readLine();
        if (header == null) throw new IOException("CSV is empty: expected a header line");
        if (header.startsWith("\uFEFF")) header = header.substring(1);
        String[] names = header.split(",", -1);
        Map<String, Integer> col = new HashMap<>();
        for (int i = 0; i < names.length; i++) {
            String name = names[i].trim().toLowerCase(Locale.ROOT);
            if (col.putIfAbsent(name, i) != null) throw new IOException("line 1: column '" + name + "' appears twice");
        }
        for (String name : REQUIRED) {
            if (!col.containsKey(name)) throw new IOException("line 1: missing column '" + name + "'");
        }
        Integer fraudCol = col.get("fraud");

        List<Transaction> out = new ArrayList<>();
        String line;
        int lineNo = 1;
        while ((line = in.readLine()) != null) {
            lineNo++;
            if (line.isBlank()) continue;
            String[] f = line.split(",", -1);
            if (f.length != names.length) {
                throw new IOException("line " + lineNo + ": expected " + names.length + " values, got " + f.length);
            }
            Row row = new Row(f, col, lineNo);
            try {
                out.add(new Transaction(
                        row.decimal("amount"),
                        row.integer("hour"),
                        row.decimal("distance_km"),
                        row.decimal("merchant_risk"),
                        row.flag("online"),
                        row.integer("tx_last_hour"),
                        fraudCol != null && row.flag("fraud")));
            } catch (IllegalArgumentException e) {
                throw new IOException("line " + lineNo + ": " + e.getMessage(), e);
            }
        }
        return out;
    }

    private record Row(String[] fields, Map<String, Integer> col, int lineNo) {

        String text(String name) {
            return fields[col.get(name)].trim();
        }

        double decimal(String name) throws IOException {
            String t = text(name);
            try {
                return Double.parseDouble(t);
            } catch (NumberFormatException e) {
                throw bad(name, t, "a number");
            }
        }

        int integer(String name) throws IOException {
            String t = text(name);
            try {
                return Integer.parseInt(t);
            } catch (NumberFormatException e) {
                throw bad(name, t, "a whole number");
            }
        }

        boolean flag(String name) throws IOException {
            String t = text(name);
            switch (t.toLowerCase(Locale.ROOT)) {
                case "true", "yes", "1": return true;
                case "false", "no", "0": return false;
                default: throw bad(name, t, "true/false, yes/no or 1/0");
            }
        }

        private IOException bad(String name, String value, String expected) {
            return new IOException("line " + lineNo + ": " + name + " should be " + expected + ", got '" + value + "'");
        }
    }
}
