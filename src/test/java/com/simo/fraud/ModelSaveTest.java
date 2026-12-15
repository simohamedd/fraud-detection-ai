package com.simo.fraud;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class ModelSaveTest {

    private static final Transaction PURCHASE = new Transaction(240, 22, 40, 0.5, true, 1, false);

    @Test
    void savingOverAnOldModelReplacesItAndLeavesNoTemporaryFiles(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("model.properties");
        FraudDetector.train(SyntheticData.generate(3_000, 1), 1).save(file);
        FraudDetector newer = FraudDetector.train(SyntheticData.generate(3_000, 2), 2);
        newer.save(file);

        assertEquals(newer.score(PURCHASE), FraudDetector.load(file).score(PURCHASE), 1e-12);
        assertEquals(List.of(file), list(dir));
    }

    @Test
    void aReaderPartWayThroughTheOldFileStillGetsTheWholeOldModel(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("model.properties");
        FraudDetector.train(SyntheticData.generate(3_000, 5), 5).save(file);
        byte[] before = Files.readAllBytes(file);
        try (InputStream reader = Files.newInputStream(file)) {
            // Writing in place would truncate the file under this reader; replacing it leaves the
            // old copy intact for anyone who already has it open.
            FraudDetector.train(SyntheticData.generate(3_000, 6), 6).save(file);
            assertArrayEquals(before, reader.readAllBytes());
        }
        assertFalse(Arrays.equals(before, Files.readAllBytes(file)), "the new model should be on disk");
    }

    @Test
    void failedSaveLeavesWhatWasThereAndCleansUp(@TempDir Path dir) throws IOException {
        // A non-empty directory can't be replaced by a file, so the final move fails.
        Path target = dir.resolve("model.properties");
        Files.createDirectory(target);
        Path inside = Files.writeString(target.resolve("keep.txt"), "keep", StandardCharsets.UTF_8);
        FraudDetector d = FraudDetector.train(SyntheticData.generate(3_000, 3), 3);

        assertThrows(IOException.class, () -> d.save(target));
        assertTrue(Files.isDirectory(target));
        assertEquals("keep", Files.readString(inside, StandardCharsets.UTF_8));
        assertEquals(List.of(target), list(dir), "no temporary file should be left behind");
    }

    private static List<Path> list(Path dir) throws IOException {
        try (Stream<Path> files = Files.list(dir)) {
            return files.sorted().toList();
        }
    }
}
