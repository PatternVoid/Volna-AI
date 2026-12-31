package id.patternvo.volna.bench;

import android.content.Context;
import android.os.Build;
import android.os.PowerManager;
import android.os.SystemClock;
import android.util.AtomicFile;
import android.util.Log;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.concurrent.CancellationException;

final class Benchmark implements Runnable {
    interface Listener {
        void update(String title, int progress, JSONObject row);
        void complete(String status, String error, JSONObject completed);
    }

    static final int THREADS = 4;
    static final int TEXT_REST_SECONDS = 45;
    static final String DEVICE = Build.MANUFACTURER + " " + Build.MODEL;
    static final String BACKEND = "CPU · arm64-v8a";
    static final boolean SIMULATED = Build.HARDWARE.contains("goldfish") ||
        Build.HARDWARE.contains("ranchu") || Build.PRODUCT.contains("sdk_") ||
        Build.MODEL.contains("Emulator") || Build.FINGERPRINT.startsWith("generic");
    static final String REPORT = "volna.json";
    private static final String[] FILES = {"LFM3-1.7B-QAD-Q4_0.gguf", "LFM3-1.7B-DFlash2-Q4_0.gguf", "24576.ids"};
    private static final long[] SIZES = {1049615680L, 231948000L, 98304L};
    private static final String[] HASHES = {
        "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452",
        "21f902addbb3c402f022a63fc2b06f94393eccc091de3c9da7f61451ddd63707",
        "2481207881e6dcc9855f1acd8e7b45291d68abbe15387b4c1892ed9e677b90ac"
    };
    private final Context context;
    private final Listener listener;
    private final String suite;
    private final boolean reverse, waitCool;
    private final int tree;
    private final String[] modes;
    private final JSONObject report = new JSONObject();
    private final JSONArray rows = new JSONArray();
    private volatile boolean stopped;
    private volatile boolean tooHot;

    Benchmark(Context context, Listener listener, String suite, boolean reverse, int tree, boolean waitCool) {
        this.context = context.getApplicationContext();
        this.listener = listener;
        this.suite = Arrays.asList("smoke", "text", "tools", "agent").contains(suite) ? suite : "paired";
        this.tree = tree == 15 || tree == 0 ? tree : 8;
        this.reverse = reverse;
        this.waitCool = waitCool;
        modes = new String[]{"Original", this.tree == 0 ? "Tree Auto" : "Tree" + this.tree, "Wide80"};
    }

    String reportName() { return suite.equals("agent") ? "agent.json" : REPORT; }

    static boolean ready(Context context) {
        for (int i = 0; i < FILES.length; i++) {
            File path = new File(context.getFilesDir(), FILES[i]);
            if (!path.isFile() || path.length() != SIZES[i]) return false;
        }
        return true;
    }

    private static int heat(Context context) {
        if (Build.VERSION.SDK_INT < 29) return -1;
        PowerManager power = context.getSystemService(PowerManager.class);
        return power == null ? -1 : power.getCurrentThermalStatus();
    }

    static String thermal(Context context) {
        switch (heat(context)) {
            case 0: return "норма";
            case 1: return "лёгкий";
            case 2: return "умеренный";
            case 3: return "высокий";
            case 4: case 5: case 6: return "критический";
            default: return "неизвестно";
        }
    }

    void stop() { stopped = true; }

    private void check() {
        if (stopped) throw new CancellationException();
        if (tooHot || heat(context) >= 3) throw new IllegalStateException("Высокий нагрев. Дайте телефону остыть.");
    }

    private void cool(int progress, boolean initial) throws Exception {
        if (!waitCool || heat(context) < (initial ? 1 : 2)) return;
        stage("Жду охлаждения", progress);
        int stable = 0;
        for (int i = 0; i < 150; i++) {
            if (stopped) throw new CancellationException();
            int level = heat(context);
            if (level <= 0 || (level == 1 && stable >= (initial ? 30 : 5))) return;
            stable = level == 1 ? stable + 1 : 0;
            Thread.sleep(1000);
        }
        throw new IllegalStateException("Телефон ещё не остыл. Дайте ему остыть перед повтором.");
    }

    private void restBeforeText(int progress) throws Exception {
        // Let heat from warm-up or the previous arm dissipate outside the timed region.
        stage("Пауза перед текстом · " + TEXT_REST_SECONDS + " с", progress);
        for (int i = 0; i < 2 * TEXT_REST_SECONDS; i++) {
            check();
            Thread.sleep(500);
        }
        cool(progress, false);
    }

    private String[] verify() throws Exception {
        if (!ready(context)) throw new IOException("Установите файлы LFM3, DFlash2 и 24576.ids с компьютера.");
        String[] paths = new String[FILES.length];
        byte[] buf = new byte[1024*1024];
        for (int i = 0; i < FILES.length; i++) {
            paths[i] = new File(context.getFilesDir(), FILES[i]).getAbsolutePath();
            MessageDigest sha = MessageDigest.getInstance("SHA-256");
            try (FileInputStream source = new FileInputStream(paths[i])) {
                int count;
                while ((count = source.read(buf)) != -1) {
                    check();
                    sha.update(buf, 0, count);
                }
            }
            if (!HASHES[i].equals(Task.hex(sha.digest()))) {
                throw new IOException("Не совпадает SHA-256 файла " + FILES[i]);
            }
        }
        return paths;
    }

    static String read(InputStream stream) throws IOException {
        try (InputStream in = stream; ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            byte[] data = new byte[8192];
            int n;
            while ((n = in.read(data)) != -1) {
                if (out.size() + n > 256*1024) throw new IOException("Слишком большой отчёт.");
                out.write(data, 0, n);
            }
            return out.toString("UTF-8");
        }
    }

    private void write(String name, String data) throws IOException {
        AtomicFile file = new AtomicFile(new File(context.getFilesDir(), name));
        FileOutputStream out = file.startWrite();
        try {
            out.write(data.getBytes(StandardCharsets.UTF_8));
            file.finishWrite(out);
        } catch (IOException e) {
            file.failWrite(out);
            throw e;
        }
    }

    private void stage(String title, int percent) throws IOException {
        write("last-stage.txt", title);
        listener.update(title, percent, null);
    }

    private ArrayList<Task> tasks() throws Exception {
        JSONArray list = new JSONArray(read(context.getAssets().open(suite.equals("agent") ? "agent.json" : "prompts.json")));
        ArrayList<Task> result = new ArrayList<>();
        for (int i = 0; i < list.length(); i++) {
            Task t = new Task(list.getJSONObject(i));
            if ("smoke".equals(suite) && !"prose_ru".equals(t.id) && !"en_check_stock".equals(t.id)) continue;
            if ("tools".equals(suite) && !t.tool || "text".equals(suite) && t.tool) continue;
            result.add(t);
        }
        if (result.isEmpty()) throw new IOException("В сборке нет заданий.");
        if (reverse) Collections.reverse(result);
        return result;
    }

    private static final class Sample {
        final JSONObject measured;
        final JSONArray inputs, tokens;
        final double rate;
        final String reason;
        Sample(JSONObject raw, JSONObject measured) throws JSONException {
            this.measured = measured;
            inputs = raw.getJSONArray("prompt_ids");
            tokens = raw.getJSONArray("tokens");
            reason = raw.getString("stop");
            rate = (tokens.length() - 1) * 1000.0 / measured.getDouble("decodeMS");
        }
    }

    private Sample generate(long handle, Task task, int mode, int cap) throws Exception {
        check();
        String before = thermal(context);
        long start = SystemClock.elapsedRealtimeNanos();
        String plan = mode == 2 ? task.proposal() : "";
        String reply = Engine.generate(handle, task.prompt, plan, mode, cap, tree);
        double elapsed = (SystemClock.elapsedRealtimeNanos() - start) / 1e6;
        String after = thermal(context);
        check(); // Discard a measurement interrupted by leaving the app.
        JSONObject raw = new JSONObject(reply);
        int n = raw.getJSONArray("tokens").length();
        double ttft = raw.getDouble("ttft_ms");
        double decode = raw.getDouble("total_ms") - ttft;
        if (n < 2 || n > cap || !(ttft > 0 && decode > 0 && elapsed > 0))
            throw new IllegalStateException("Некорректные параметры замера.");
        JSONArray passes = raw.getJSONArray("passes");
        int verified = 0, width = 1, accepted = 0;
        for (int j = 0; j < passes.length(); j++) {
            JSONObject pass = passes.getJSONObject(j);
            int w = pass.getInt("width");
            if (mode == 0 && w != 1) throw new IllegalStateException("Неверный режим Original.");
            if (w > 1 && (mode == 1 ? "tree" : "schema").equals(pass.getString("source"))) {
                verified++;
                width = Math.max(width,w);
                accepted += pass.getInt("accepted");
            }
        }
        if (mode > 0 && verified == 0 || mode == 2 && cap >= 160 && width != 80 ||
                mode == 1 && cap >= 40 && (tree == 0 ? width != 8 && width != 15 : width != tree))
            throw new IllegalStateException("Движок не подтвердил режим " + modes[mode] + ".");
        String reason = raw.getString("stop");
        if (!"eos".equals(reason) && !("limit".equals(reason) && n == cap))
            throw new IllegalStateException("Генерация прервана.");
        JSONObject m = new JSONObject().put("tokens",n).put("decodeMS",decode).put("ttftMS",ttft)
            .put("elapsedMS",elapsed).put("reason",reason).put("thermalStart",before).put("thermalEnd",after)
            .put("verificationPasses",verified).put("steps",passes.length()).put("maxWidth",width)
            .put("accepted",accepted).put("gpuLayers",0);
        m.put("repackedQ4",raw.optInt("repacked_q4_tensors",0));
        byte[] ids = raw.getJSONArray("tokens").toString().getBytes("UTF-8");
        m.put("tokensSHA256",Task.hex(MessageDigest.getInstance("SHA-256").digest(ids)));
        if (task.tool) m.put("valid","eos".equals(reason) && task.valid(raw.getString("text")));
        return new Sample(raw,m);
    }

    private static int difference(JSONArray a, JSONArray b) throws JSONException {
        int n = Math.min(a.length(), b.length());
        for (int i = 0; i < n; i++) if (a.getInt(i) != b.getInt(i)) return i + 1;
        return a.length() == b.length() ? 0 : n + 1;
    }

    private JSONObject compare(Task item, Sample a, Sample b, int fast) throws JSONException {
        int first = difference(a.tokens, b.tokens);
        boolean exact = first == 0 && a.reason.equals(b.reason) && difference(a.inputs,b.inputs) == 0;
        JSONObject row = new JSONObject().put("id",item.id).put("label",item.label).put("lang",item.lang)
            .put("mode",modes[fast]).put("baseline",a.measured).put("optimized",b.measured)
            .put("exact",exact).put("original",a.rate).put("accelerated",b.rate);
        if (first > 0) row.put("firstDifference",first);
        if (exact && !SIMULATED && (!item.tool || a.measured.getBoolean("valid") && b.measured.getBoolean("valid")))
            row.put("speedup",b.rate/a.rate);
        return row;
    }

    private void agent(long handle) throws Exception {
        // Keep the model loaded, with no inference in the idle intervals.
        ArrayList<Task> tasks = tasks();
        report.put("idleSeconds",30).put("measuresSpeedup",false);
        for (int i=0; i<tasks.size(); i++) {
            Task t = tasks.get(i);
            stage(t.label + " · " + t.lang, 100*i/tasks.size());
            long started = System.currentTimeMillis();
            Sample result = generate(handle, t, 2, 96);
            check();
            JSONObject row = new JSONObject().put("id",t.id).put("label",t.label).put("lang",t.lang)
                .put("mode","Wide80").put("startedMS",started).put("optimized",result.measured);
            rows.put(row);
            write(reportName(),report.toString(2));
            listener.update(t.label,100*(i+1)/tasks.size(),row);
            stage("Пауза 30 с · модель в памяти",100*(i+1)/tasks.size());
            for (int n=0; n<60; n++) {
                Thread.sleep(500);
                check();
            }
            row.put("afterIdle",thermal(context));
        }
    }

    private void measure(long handle) throws Exception {
        ArrayList<Task> tasks = tasks();
        boolean paceText = waitCool && ("paired".equals(suite) || "text".equals(suite));
        report.put("textRestSeconds", paceText ? TEXT_REST_SECONDS : 0);
        for (int mode = 0; mode < 3; mode++) {
            Task warmup = null;
            for (Task t : tasks) if (t.tool == (mode == 2)) { warmup = t; break; }
            if (warmup == null && mode == 0) warmup = tasks.get(0);
            if (warmup == null) continue;
            stage("Прогрев · " + modes[mode],0);
            generate(handle,warmup,mode,mode == 2 ? 81 : 24);
        }
        int total = tasks.size();
        for (int i = 0; i < total; i++) {
            Task t = tasks.get(i);
            int fast = t.tool ? 2 : 1;
            if (!paceText || t.tool) cool(100*i/total, false);
            boolean originalFirst = (i%2 == 0) != (reverse && total%2 == 1);
            int cap = t.tool ? 320 : "smoke".equals(suite) ? 40 : 192;
            Sample[] pair = new Sample[2];
            for (int j = 0; j < 2; j++) {
                int index = originalFirst ? j : 1-j;
                int mode = index == 0 ? 0 : fast;
                int progress = 50*(2*i+j)/total;
                if (paceText && !t.tool) restBeforeText(progress);
                stage(t.label + " · " + t.lang + " · " + modes[mode], progress);
                pair[index] = generate(handle,t,mode,cap);
            }
            check();
            JSONObject row = compare(t,pair[0],pair[1],fast);
            rows.put(row);
            write(reportName(), report.toString(2));
            listener.update(t.label + " · " + t.lang,100*(i+1)/total,row);
        }
    }

    public void run() {
        String status = "failed", error = null;
        try {
            report.put("hardware",DEVICE).put("os",Build.VERSION.RELEASE).put("platform","Android")
                .put("sdk",Build.VERSION.SDK_INT).put("started",System.currentTimeMillis()/1000.0)
                .put("build",read(context.getAssets().open("build.txt")).trim()).put("waitCool",waitCool)
                .put("backend",BACKEND).put("threads",THREADS).put("simulated",SIMULATED)
                .put("suite",suite).put("reverse",reverse).put("treeWidth",tree)
                .put("status","running").put("rows",rows);
            if (Build.VERSION.SDK_INT >= 31) report.put("soc",Build.SOC_MODEL);
            write(reportName(),report.toString(2));
            cool(0, true);
            check();
            stage("Проверяю файлы модели",0);
            String[] paths = verify();
            stage("Загружаю LFM3 · CPU",0);
            long handle = Engine.create(paths[0],paths[1],paths[2],THREADS);
            if (handle == 0) throw new IllegalStateException("Не удалось загрузить модель.");
            Thread guard = new Thread(() -> {
                try {
                    while (!Thread.currentThread().isInterrupted()) {
                        if (stopped || heat(context) >= 3) {
                            tooHot = !stopped;
                            Engine.interrupt();
                            return;
                        }
                        Thread.sleep(750);
                    }
                } catch (InterruptedException done) {
                    Thread.currentThread().interrupt();
                }
            }, "VolnaThermal");
            try {
                guard.start();
                if ("agent".equals(suite)) agent(handle); else measure(handle);
            } finally {
                guard.interrupt();
                try { guard.join(); } finally { Engine.destroy(handle); }
            }
            check();
            status = "done";
        } catch (CancellationException cancelled) {
            status = "stopped";
        } catch (Exception | LinkageError problem) {
            error = problem.getMessage();
            if (error == null) error = "Ошибка загрузки модели.";
            Log.e("VolnaLab","Benchmark failed",problem);
        }
        try {
            report.put("status",status).put("error",error);
            write(reportName(),report.toString(2));
            write("last-stage.txt",status);
        } catch (Exception issue) {
            status = "failed";
            error = "Не удалось сохранить результат.";
        }
        listener.complete(status,error,"done".equals(status) && !stopped ? report : null);
    }
}
