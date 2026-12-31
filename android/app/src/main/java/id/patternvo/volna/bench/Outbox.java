package id.patternvo.volna.bench;

import android.content.SharedPreferences;
import android.os.Build;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;
import java.security.NoSuchAlgorithmException;

/** Only generated summaries enter this private queue. Retry requires a tap. */
final class Outbox {
    private static final int LIMIT = 16;
    private static final String KEY = "pending";

    private static JSONArray pending(SharedPreferences prefs) throws JSONException {
        return new JSONArray(prefs.getString(KEY, "[]"));
    }

    static int count(SharedPreferences prefs) {
        try {
            return pending(prefs).length();
        } catch (JSONException e) {
            return 0;
        }
    }

    static boolean acceptRelay(SharedPreferences prefs, File files) {
        try {
            JSONArray queue = pending(prefs);
            if (queue.length() > LIMIT) return false;
            return RelayReceipts.consume(files,queue,
                remaining -> prefs.edit().putString(KEY,remaining).commit());
        } catch (JSONException | NoSuchAlgorithmException ignored) {
            return false;
        }
    }

    // Called by the serial worker. Only a fresh measurement is sent automatically.
    static String send(SharedPreferences prefs, JSONObject report) {
        if (prefs.getBoolean("local",false) || Benchmark.SIMULATED) return "Только локальный отчёт.";
        try {
            JSONArray queue = pending(prefs);
            int index = 0;
            if (report != null) {
                String body = VolnaShare.encode(report, Build.MODEL);
                for (; index < queue.length(); index++) {
                    if (body.equals(queue.getString(index))) break;
                }
                if (index == queue.length()) {
                    if (queue.length() >= LIMIT)
                        return "Очередь заполнена. Этот отчёт сохранён только на телефоне.";
                    queue.put(body);
                    if (!prefs.edit().putString(KEY,queue.toString()).commit())
                        return "Не удалось сохранить сводку для отправки.";
                }
            }
            String summary = queue.getString(index);
            try {
                VolnaShare.upload(summary);
            } catch (Exception e) {
                return "Сервер не подтвердил приём. Сводка сохранена для повтора.";
            }
            queue.remove(index);
            if (!prefs.edit().putString(KEY,queue.toString()).commit())
                return "Сводка принята. Не удалось обновить очередь на телефоне.";
            return null;
        } catch (JSONException e) {
            return "Некорректная сводка. Отчёт остался на телефоне.";
        }
    }
}
