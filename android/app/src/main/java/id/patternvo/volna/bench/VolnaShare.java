package id.patternvo.volna.bench;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.CookieHandler;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.List;

import javax.net.ssl.HttpsURLConnection;

/** The wire format contains coarse device classes, fixed task names and integer measurements. */
final class VolnaShare {
    static final String HOST = "volna.patternvo.id";
    private static final List<String> TASKS = Arrays.asList("prose_ru", "prose_en",
        "ru_truck_eta", "en_truck_eta", "ru_check_stock", "en_check_stock");
    private static final List<String> AGENT = Arrays.asList("single_ru_truck_eta",
        "single_en_check_stock", "single_ru_check_stock", "single_en_truck_eta");

    private static void require(boolean valid) throws JSONException {
        if (!valid) throw new JSONException("Unsupported benchmark summary");
    }

    private static int thermal(String label) {
        switch (label) {
            case "норма": return 0;
            case "лёгкий": return 1;
            case "умеренный": return 2;
            case "высокий": return 3;
            case "критический": return 4;
            default: return -1;
        }
    }

    private static String sample(JSONObject m, int cap, boolean packed) throws JSONException {
        int tokens = m.getInt("tokens");
        long decode = Math.round(m.getDouble("decodeMS") * 1000.0);
        long elapsed = Math.round(m.getDouble("elapsedMS") * 1000.0);
        require(tokens > 1 && tokens <= cap && decode > 0 && decode < elapsed && elapsed <= 600000000
            && m.getInt("gpuLayers") == 0 && (m.getInt("repackedQ4") > 0) == packed);
        return "[" + tokens + "," + decode + "," + elapsed + "," + thermal(m.getString("thermalStart"))
                + "," + thermal(m.getString("thermalEnd")) + "]";
    }

    // Emit sorted ASCII keys directly. Never forward a local report, hash, sensor log or free text.
    static String encode(JSONObject report, String device) throws JSONException {
        require("done".equals(report.getString("status")) && report.isNull("error")
            && Boolean.FALSE.equals(report.get("simulated")) && "Android".equals(report.getString("platform"))
            && report.getInt("treeWidth") == 8 && report.getInt("threads") == 4);
        String suite = report.getString("suite");
        List<String> tasks;
        switch (suite) {
            case "paired": tasks = TASKS; break;
            case "text": tasks = TASKS.subList(0, 2); break;
            case "tools": tasks = TASKS.subList(2, 6); break;
            case "agent": tasks = AGENT; break;
            default: throw new JSONException("Unsupported benchmark suite");
        }
        String build = report.getString("build");
        require(build.matches("(armv8-a|armv8\\.2-a\\+dotprod\\+fp16) / q4_repack=[01]"));
        boolean packed = build.endsWith("=1");
        String config = (build.startsWith("armv8-a") ? "armv8" : "sdot") + (packed ? "-packed" : "");
        if (device == null || !device.matches("SM-[A-Z][0-9]{3}[A-Z0-9]{0,3}|Pixel ([4-9]a?|10)"))
            device = "Android";
        String major = report.getString("os").split("\\.", 2)[0];
        require(major.matches("9|[1-9][0-9]"));
        boolean reverse = report.getBoolean("reverse");
        JSONArray rows = report.getJSONArray("rows");
        require(rows.length() == tasks.size());
        StringBuilder body = new StringBuilder("{\"config\":\"").append(config)
            .append("\",\"device\":\"").append(device).append("\",\"os\":").append(major)
            .append(",\"platform\":\"android\",\"protocol\":\"volna-mobile-v1\",\"reverse\":")
            .append(reverse).append(",\"rows\":[");
        for (int i = 0; i < rows.length(); i++) {
            JSONObject row = rows.getJSONObject(i);
            String id = tasks.get(reverse ? tasks.size()-1-i : i);
            boolean text = id.startsWith("prose");
            require(id.equals(row.getString("id")) && (text ? "Tree8" : "Wide80").equals(row.getString("mode")));
            JSONObject b = row.getJSONObject("optimized");
            int cap = text ? 192 : tasks == AGENT ? 96 : 320;
            boolean valid = text || b.getBoolean("valid");
            if (i > 0) body.append(',');
            body.append('{');
            if (tasks == AGENT) {
                body.append("\"b\":").append(sample(b, cap, packed));
            } else {
                JSONObject a = row.getJSONObject("baseline");
                valid &= text || a.getBoolean("valid");
                boolean exact = row.getBoolean("exact") && a.getInt("tokens") == b.getInt("tokens")
                    && a.getString("reason").equals(b.getString("reason"))
                    && a.getString("tokensSHA256").equals(b.getString("tokensSHA256"));
                body.append("\"a\":").append(sample(a, cap, packed))
                    .append(",\"b\":").append(sample(b, cap, packed)).append(",\"exact\":").append(exact);
            }
            body.append(",\"id\":\"").append(id).append("\",\"valid\":").append(valid).append('}');
        }
        return body.append("],\"suite\":\"").append(suite).append("\"}").toString();
    }

    private static String post(String route, byte[] bytes, String ticket) throws IOException {
        HttpsURLConnection conn = (HttpsURLConnection) new URL("https://" + HOST + route).openConnection();
        try {
            conn.setInstanceFollowRedirects(false);
            conn.setUseCaches(false);
            conn.setConnectTimeout(10000);
            conn.setReadTimeout(10000);
            conn.setRequestMethod("POST");
            conn.setRequestProperty("User-Agent", "VolnaAndroid/1");
            conn.setRequestProperty("Content-Type", "application/json");
            conn.setRequestProperty("Accept-Encoding", "identity");
            if (ticket != null) conn.setRequestProperty("X-Volna-Ticket", ticket);
            conn.setDoOutput(true);
            conn.setFixedLengthStreamingMode(bytes.length);
            try (OutputStream out = conn.getOutputStream()) {
                out.write(bytes);
            }
            int code = conn.getResponseCode();
            if (code != 200 && !(ticket != null && code == 201)) throw new IOException("HTTP " + code);
            try (InputStream in = conn.getInputStream(); ByteArrayOutputStream out = new ByteArrayOutputStream()) {
                byte[] buf = new byte[1024];
                int n;
                while ((n = in.read(buf)) != -1) {
                    if (out.size() + n > 1024) throw new IOException("Oversized reply");
                    out.write(buf, 0, n);
                }
                return out.toString("US-ASCII");
            }
        } finally {
            conn.disconnect();
        }
    }

    static void upload(String summary) throws IOException, NoSuchAlgorithmException {
        if (summary.length() > 8192 || !summary.startsWith("{\"config\":\""))
            throw new IOException("Invalid summary");
        // The standalone benchmark has no sign-in, browser session or cookie jar.
        CookieHandler.setDefault(null);
        byte[] body = summary.getBytes(StandardCharsets.US_ASCII);
        String key = Task.hex(MessageDigest.getInstance("SHA-256").digest(body));
        byte[] challenge = ("{\"sha256\":\"" + key + "\"}").getBytes(StandardCharsets.US_ASCII);
        String reply = post("/v1/challenge", challenge, null);
        if (!reply.matches("\\{\"ticket\":\"[0-9a-f]{96}\"\\}")) throw new IOException("Invalid ticket");
        String ticket = reply.substring(11, reply.length()-2);
        String receipt = post("/v1/results", body, ticket);
        if (!receipt.equals("{\"id\":\"" + key + "\"}")) throw new IOException("Unexpected receipt");
    }
}
