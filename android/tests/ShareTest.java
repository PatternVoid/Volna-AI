package id.patternvo.volna.bench;

import org.json.JSONException;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.cert.Certificate;
import javax.net.ssl.HttpsURLConnection;

/** Offline JVM checks. All HTTPS connections terminate in a fake transport. */
public final class ShareTest {
    private static final String TICKET = "a".repeat(96);
    private static String body, key, scenario;
    private static int calls;

    private static void check(boolean ok) {
        if (!ok) throw new AssertionError(scenario);
    }

    private static final class Fake extends HttpsURLConnection {
        private final ByteArrayOutputStream request = new ByteArrayOutputStream();
        private final boolean challenge;
        Fake(URL url) {
            super(url);
            challenge = calls++ == 0;
            check(url.toString().equals("https://volna.patternvo.id/v1/" + (challenge ? "challenge" : "results")));
        }
        public OutputStream getOutputStream() { return request; }
        public int getResponseCode() {
            check(!getInstanceFollowRedirects() && !getUseCaches());
            check("POST".equals(getRequestMethod()) && getRequestProperty("Cookie") == null);
            check("application/json".equals(getRequestProperty("Content-Type")));
            check(fixedContentLength == request.size());
            String actual = request.toString(StandardCharsets.US_ASCII);
            if (challenge) {
                check(actual.equals("{\"sha256\":\"" + key + "\"}"));
                return scenario.equals("redirect") ? 302 : 200;
            }
            check(actual.equals(body) && TICKET.equals(getRequestProperty("X-Volna-Ticket")));
            return scenario.equals("duplicate") ? 200 : 201;
        }
        public InputStream getInputStream() {
            String value = challenge ? "{\"ticket\":\"" + TICKET + "\"}" : "{\"id\":\"" + key + "\"}";
            if (scenario.equals("oversized")) value = "z".repeat(1025);
            if (scenario.equals("wrong") && !challenge) value = "{\"id\":\"unknown\"}";
            if (scenario.equals("malformed") && challenge) value = "{}";
            return new ByteArrayInputStream(value.getBytes(StandardCharsets.US_ASCII));
        }
        public void disconnect() {}
        public void connect() { throw new AssertionError("No live network permitted"); }
        public boolean usingProxy() { return false; }
        public String getCipherSuite() { return ""; }
        public Certificate[] getLocalCertificates() { return null; }
        public Certificate[] getServerCertificates() { return null; }
    }

    private static void reject(JSONObject candidate) throws Exception {
        try {
            VolnaShare.encode(candidate, "SM-G986B");
            throw new AssertionError("Unexpected upload candidate");
        } catch (JSONException expected) { }
    }

    private static void verifyRelay(String other) throws Exception {
        Path root = Files.createTempDirectory("volna-receipts-");
        Path receipt = root.resolve("relay-receipt-" + key + ".txt");
        Path unrelated = root.resolve("relay-receipt-" + "e".repeat(64) + ".txt");
        JSONArray queued = new JSONArray().put(other).put(body);
        RelayReceipts.Commit forbidden = remaining -> { throw new AssertionError("Unexpected commit"); };
        try {
            Files.writeString(unrelated, key);
            check(!RelayReceipts.consume(root.toFile(),queued,forbidden));
            for (String bad : new String[]{"", key + "\n", "0".repeat(64), key.substring(1)}) {
                Files.writeString(receipt,bad);
                check(!RelayReceipts.consume(root.toFile(),queued,forbidden) && Files.exists(receipt));
            }
            Files.writeString(receipt,key);
            check(!RelayReceipts.consume(root.toFile(),queued,remaining -> false));
            check(Files.exists(receipt));
            check(RelayReceipts.consume(root.toFile(),queued,remaining -> {
                check(Files.exists(receipt));
                check(remaining.equals(new JSONArray().put(other).toString()));
                return true;
            }));
            check(!Files.exists(receipt) && Files.exists(unrelated));
            check(!RelayReceipts.consume(root.toFile(),queued,forbidden));
        } finally {
            Files.deleteIfExists(receipt);
            Files.deleteIfExists(unrelated);
            Files.deleteIfExists(root);
        }
    }

    public static void main(String[] args) throws Exception {
        URL.setURLStreamHandlerFactory(protocol -> new URLStreamHandler() {
            protected URLConnection openConnection(URL url) { return new Fake(url); }
        });
        Path dir = Path.of(args[0]);
        String text = Files.readString(dir.resolve("text.json"));
        reject(new JSONObject(Files.readString(dir.resolve("paired.json")))); // thermal stop
        reject(new JSONObject(text).put("simulated", true));
        reject(new JSONObject(text).put("suite", "smoke"));
        reject(new JSONObject(text).put("treeWidth", 15));
        reject(new JSONObject(text).put("status", "stopped"));
        reject(new JSONObject(text).put("reverse", true));
        String agent = VolnaShare.encode(new JSONObject(Files.readString(dir.resolve("agent.json"))), "secret-device");
        check(agent.contains("\"device\":\"Android\"") && !agent.contains("secret") && !agent.contains("\"a\":"));
        JSONObject local = new JSONObject(text).put("hardware","private-id").put("output","private-output");
        body = VolnaShare.encode(local, "SM-G986B");
        check(!body.contains("private-") && !body.contains("SHA256") && !body.contains("started"));
        check(body.contains("\"device\":\"SM-G986B\"") && body.contains("\"config\":\"sdot-packed\""));
        key = Task.hex(MessageDigest.getInstance("SHA-256").digest(body.getBytes(StandardCharsets.US_ASCII)));
        verifyRelay(agent);
        check(calls == 0);
        for (String name : new String[]{"ok", "duplicate", "redirect", "oversized", "wrong", "malformed"}) {
            scenario = name;
            calls = 0;
            try {
                VolnaShare.upload(body);
                check(calls == 2 && (name.equals("ok") || name.equals("duplicate")));
            } catch (IOException failure) {
                check(!name.equals("ok") && !name.equals("duplicate"));
                check(calls == (name.equals("wrong") ? 2 : 1));
            }
        }
        System.out.println("Android summary filters, USB receipts and mock HTTPS checks passed.");
    }
}
