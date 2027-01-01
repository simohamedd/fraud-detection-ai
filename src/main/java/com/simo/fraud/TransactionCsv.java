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
import java.util.regex.Pattern;

/**
 * Reads transactions from a CSV file, so the detector can be trained on or score real exported
 * data rather than {@link SyntheticData}.
 *
 * <p>The first line is a header naming the columns, in any order and any case:
 * {@code amount, hour, distance_km, merchant_risk, online, tx_last_hour} and, optionally,
 * {@code fraud}. Without a {@code fraud} column every transaction is read as genuine, which is
 * fine for scoring unlabelled traffic but not for training. Extra columns (an id, a timestamp)
 * are ignored. {@code online} and {@code fraud} accept true/false, yes/no or 1/0. Blank lines
 * are skipped. {@code hour} takes a whole number or a 24-hour clock time ({@code 13:45},
 * {@code 03:05:12}), of which only the hour is used. Any field may be wrapped in double quotes, as spreadsheet and bank exports often
 * do; a quoted field can contain commas, and {@code ""} inside it stands for one quote. A quoted
 * field can't span lines.
 *
 * <p>Decimal columns take an optional sign, an optional exponent and, as exports often write
 * amounts, thousands separators in groups of three ({@code "1,250.00"}; the field has to be quoted
 * for the comma to survive). Anything else {@code Double.parseDouble} would accept, such as
 * {@code 12f}, hex or {@code NaN}, is rejected as not a number.
 *
 * <p>Many European exports separate columns with {@code ;} and write numbers with a decimal comma.
 * If the header has no comma but does have a semicolon, the whole file is read that way: fields
 * are split on {@code ;}, a comma is the decimal point and a dot groups thousands
 * ({@code 1.250,00}). In that mode a dot anywhere else, as in {@code 18.40}, is rejected rather
 * than guessed at, since {@code 1.250} would mean one thing and {@code 1.25} another.
 */
public final class TransactionCsv {

    /** A plain decimal, optionally with correctly grouped thousands separators and an exponent. */
    private static final Pattern DECIMAL =
            Pattern.compile("[+-]?(?:(?:\\d{1,3}(?:,\\d{3})+|\\d+)(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?");

    /** The same with a decimal comma and dots between thousands, as semicolon-separated files write them. */
    private static final Pattern DECIMAL_COMMA =
            Pattern.compile("[+-]?(?:(?:\\d{1,3}(?:\\.\\d{3})+|\\d+)(?:,\\d*)?|,\\d+)(?:[eE][+-]?\\d+)?");

    /** A 24-hour clock time, {@code HH:MM} or {@code HH:MM:SS}; only the hour is kept. */
    private static final Pattern CLOCK_TIME = Pattern.compile("(\\d{1,2}):([0-5]\\d)(?::([0-5]\\d))?");

    private static final String[] REQUIRED = {"amount", "hour", "distance_km", "merchant_risk", "online", "tx_last_hour"};

    private TransactionCsv() {
    }

    /** @throws IOException if the file can't be read or a line is malformed (the message gives the line and column) */
    public static List<Transaction> read(Path file) throws IOException {
        return readRows(file).transactions();
    }

    /** @throws IOException if the input can't be read or a line is malformed (the message gives the line and column) */
    public static List<Transaction> read(Reader input) throws IOException {
        return readRows(input).transactions();
    }

    /**
     * What was read from a file: the transactions, the line each one came from (counting the
     * header as line 1, the same numbering as error messages and a spreadsheet's row numbers), and
     * whether the file had a {@code fraud} column, so callers can tell real labels from the
     * all-genuine default.
     */
    public record Rows(List<Transaction> transactions, List<Integer> lines, boolean labelled) {
        public Rows {
            transactions = List.copyOf(transactions);
            lines = List.copyOf(lines);
        }
    }

    /** Like {@link #read(Path)}, but also gives each transaction's line and whether the file is labelled. */
    public static Rows readRows(Path file) throws IOException {
        try (Reader r = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            return readRows(r);
        }
    }

    /** Like {@link #read(Reader)}, but also gives each transaction's line and whether the input is labelled. */
    public static Rows readRows(Reader input) throws IOException {
        BufferedReader in = new BufferedReader(input);
        String header = in.readLine();
        if (header == null) throw new IOException("CSV is empty: expected a header line");
        if (header.startsWith("\uFEFF")) header = header.substring(1);
        String[] names = split(header, 1);
        char separator = ',';
        if (names.length == 1 && header.indexOf(';') >= 0) {
            separator = ';';
            names = split(header, 1, ';');
        }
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
        List<Integer> lines = new ArrayList<>();
        String line;
        int lineNo = 1;
        while ((line = in.readLine()) != null) {
            lineNo++;
            if (line.isBlank()) continue;
            String[] f = split(line, lineNo, separator);
            if (f.length != names.length) {
                throw new IOException("line " + lineNo + ": expected " + names.length + " values, got " + f.length);
            }
            Row row = new Row(f, col, lineNo, separator == ';');
            try {
                out.add(new Transaction(
                        row.decimal("amount"),
                        row.hour(),
                        row.decimal("distance_km"),
                        row.decimal("merchant_risk"),
                        row.flag("online"),
                        row.integer("tx_last_hour"),
                        fraudCol != null && row.flag("fraud")));
                lines.add(lineNo);
            } catch (IllegalArgumentException e) {
                throw new IOException("line " + lineNo + ": " + e.getMessage(), e);
            }
        }
        return new Rows(out, lines, fraudCol != null);
    }

    /**
     * Splits one line into fields. A field that starts with a double quote (after any spaces) runs
     * to the matching closing quote, so it may contain commas, and {@code ""} inside it is a
     * literal quote. Unquoted fields are returned as they are; callers trim them.
     *
     * @throws IOException if a quote is never closed or is followed by anything but a comma
     */
    static String[] split(String line, int lineNo) throws IOException {
        return split(line, lineNo, ',');
    }

    /** Like {@link #split(String, int)}, with {@code separator} between fields instead of a comma. */
    static String[] split(String line, int lineNo, char separator) throws IOException {
        List<String> fields = new ArrayList<>();
        int i = 0, n = line.length();
        while (true) {
            int start = i;
            while (i < n && (line.charAt(i) == ' ' || line.charAt(i) == '\t')) i++;
            if (i < n && line.charAt(i) == '"') {
                StringBuilder value = new StringBuilder();
                i++;
                while (true) {
                    if (i >= n) {
                        throw new IOException("line " + lineNo + ": quoted value in column " + (fields.size() + 1) + " is never closed");
                    }
                    char c = line.charAt(i++);
                    if (c != '"') {
                        value.append(c);
                    } else if (i < n && line.charAt(i) == '"') {
                        value.append('"');
                        i++;
                    } else {
                        break;
                    }
                }
                while (i < n && (line.charAt(i) == ' ' || line.charAt(i) == '\t')) i++;
                if (i < n && line.charAt(i) != separator) {
                    throw new IOException("line " + lineNo + ": unexpected text after the closing quote in column " + (fields.size() + 1));
                }
                fields.add(value.toString());
            } else {
                int comma = line.indexOf(separator, start);
                i = comma < 0 ? n : comma;
                fields.add(line.substring(start, i));
            }
            if (i >= n) return fields.toArray(new String[0]);
            i++; // skip the separator
        }
    }

    private record Row(String[] fields, Map<String, Integer> col, int lineNo, boolean decimalComma) {

        String text(String name) {
            return fields[col.get(name)].trim();
        }

        double decimal(String name) throws IOException {
            String t = text(name);
            if (!(decimalComma ? DECIMAL_COMMA : DECIMAL).matcher(t).matches()) {
                throw bad(name, t, decimalComma ? "a number with a decimal comma" : "a number");
            }
            String plain = decimalComma ? t.replace(".", "").replace(',', '.') : t.replace(",", "");
            try {
                return Double.parseDouble(plain);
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

        /**
         * The hour of the purchase: a whole number, or a 24-hour clock time such as {@code 13:45} or
         * {@code 03:05:12}, as exports usually write it. Whether the hour is 0-23 is left to
         * {@link Transaction}, so the message is the same either way.
         */
        int hour() throws IOException {
            String t = text("hour");
            java.util.regex.Matcher clock = CLOCK_TIME.matcher(t);
            if (clock.matches()) return Integer.parseInt(clock.group(1));
            try {
                return Integer.parseInt(t);
            } catch (NumberFormatException e) {
                throw bad("hour", t, "a whole number or a 24-hour time like 13:45");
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
