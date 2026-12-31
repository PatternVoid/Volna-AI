package id.patternvo.volna.bench;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

final class Task {
    final String id, lang, prompt, label;
    final boolean tool;
    private final String reference;
    private static final Pattern CODE = Pattern.compile("\\b[A-Z]+[0-9]+\\b");
    private static final Pattern CALL = Pattern.compile(
        "<tool_call>\\s*<function=([\\w.-]+)>\\s*((?:<parameter=[\\w.-]+>\\s*[\\w.-]+\\s*</parameter>\\s*)+)</function>\\s*</tool_call>");
    private static final Pattern FIELD = Pattern.compile("<parameter=([\\w.-]+)>\\s*([\\w.-]+)\\s*</parameter>");

    Task(JSONObject obj) throws JSONException {
        id = obj.getString("key");
        lang = obj.getString("lang");
        prompt = obj.getString("prompt");
        tool = obj.getBoolean("tool");
        reference = tool ? obj.getString("reference") : "";
        label = !tool ? "Текст" : id.contains("stock") ? "Наличие товара" : "Время прибытия машин";
    }

    static String hex(byte[] bytes) {
        final String alphabet = "0123456789abcdef";
        StringBuilder out = new StringBuilder(2 * bytes.length);
        for (byte b : bytes) out.append(alphabet.charAt((b >>> 4) & 15)).append(alphabet.charAt(b & 15));
        return out.toString();
    }

    private String between(String start, String end) {
        int a = prompt.lastIndexOf(start);
        int b = prompt.indexOf(end, a + start.length());
        if (a == -1 || b == -1) throw new IllegalArgumentException("Неверная разметка запроса.");
        return prompt.substring(a + start.length(), b).trim();
    }

    // Generate a proposal exclusively from the input schema and user records.
    String proposal() throws JSONException {
        JSONObject schema = new JSONObject(between("<tools>", "</tools>"));
        JSONArray fields = schema.getJSONObject("parameters").getJSONArray("required");
        String request = between("<|im_start|>user", "<|im_end|>");
        String items = request.substring(request.lastIndexOf('\n') + 1);
        StringBuilder out = new StringBuilder();
        for (String item : items.split(",")) {
            Matcher codes = CODE.matcher(item);
            if (out.length() > 0) out.append("\n\n");
            out.append("<tool_call>\n<function=").append(schema.getString("name")).append(">\n");
            for (int i = 0; i < fields.length(); i++) {
                if (!codes.find()) throw new IllegalArgumentException("В запросе не хватает полей.");
                out.append("<parameter=").append(fields.getString(i)).append(">\n")
                   .append(codes.group()).append("\n</parameter>\n");
            }
            if (codes.find()) throw new IllegalArgumentException("В запросе лишние поля.");
            out.append("</function>\n</tool_call>");
        }
        return out.toString();
    }

    // The compiled-in reference digest is checked only after generation.
    boolean valid(String response) throws NoSuchAlgorithmException {
        Matcher calls = CALL.matcher(response);
        int offset = 0;
        ArrayList<String> lines = new ArrayList<>();
        while (calls.find()) {
            if (!response.substring(offset, calls.start()).trim().isEmpty()) return false;
            Matcher fields = FIELD.matcher(calls.group(2));
            TreeMap<String,String> args = new TreeMap<>();
            while (fields.find()) {
                if (args.put(fields.group(1), fields.group(2)) != null) return false;
            }
            StringBuilder line = new StringBuilder(calls.group(1));
            for (Map.Entry<String,String> arg : args.entrySet()) {
                line.append('|').append(arg.getKey()).append('=').append(arg.getValue());
            }
            lines.add(line.toString());
            offset = calls.end();
        }
        if (lines.isEmpty() || !response.substring(offset).trim().isEmpty()) return false;
        byte[] canonical = String.join("\n",lines).getBytes(StandardCharsets.UTF_8);
        return reference.equals(hex(MessageDigest.getInstance("SHA-256").digest(canonical)));
    }
}
