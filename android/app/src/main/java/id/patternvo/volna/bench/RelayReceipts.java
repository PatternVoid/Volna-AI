package id.patternvo.volna.bench;

import org.json.JSONArray;
import org.json.JSONException;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.LinkedHashSet;

/** Consume only receipts for exact summaries already in the app's private outbox. */
final class RelayReceipts {
    interface Commit { boolean save(String remaining); }

    private static boolean matches(Path receipt, String key) {
        if (!Files.isRegularFile(receipt, LinkOption.NOFOLLOW_LINKS)) return false;
        try (InputStream in = Files.newInputStream(receipt)) {
            for (int i = 0; i < key.length(); i++) {
                if (in.read() != key.charAt(i)) return false;
            }
            return in.read() == -1;
        } catch (IOException ignored) {
            return false;
        }
    }

    static boolean consume(File folder, JSONArray queue, Commit commit) throws JSONException, NoSuchAlgorithmException {
        if (queue.length() == 0) return false;
        MessageDigest sha = MessageDigest.getInstance("SHA-256");
        JSONArray remaining = new JSONArray();
        LinkedHashSet<Path> matched = new LinkedHashSet<>();
        for (int i = 0; i < queue.length(); i++) {
            Object value = queue.get(i);
            if (value instanceof String) {
                String key = Task.hex(sha.digest(((String) value).getBytes(StandardCharsets.UTF_8)));
                Path receipt = folder.toPath().resolve("relay-receipt-" + key + ".txt");
                if (matches(receipt,key) && matched.add(receipt)) continue;
            }
            remaining.put(value);
        }
        if (matched.isEmpty() || !commit.save(remaining.toString())) return false;
        for (Path receipt : matched) {
            try {
                Files.deleteIfExists(receipt);
            } catch (IOException ignored) {
                // The queue commit succeeded. An orphan receipt cannot acknowledge a different run.
            }
        }
        return true;
    }
}
