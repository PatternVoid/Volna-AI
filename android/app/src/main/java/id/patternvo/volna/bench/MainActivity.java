package id.patternvo.volna.bench;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.SharedPreferences;
import android.content.res.ColorStateList;
import android.graphics.Canvas;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.Shader;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.os.Build;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity implements Benchmark.Listener {
    private static final int NIGHT = 0xff070f22, PANEL = 0xff101e39, MINT = 0xff80ffdb,
        MIST = 0xffbed3ef, ALERT = 0xffffc487, WHITE = 0xffffffff, LINE = 0x22ffffff;
    private static final int FILL = ViewGroup.LayoutParams.MATCH_PARENT, AUTO = ViewGroup.LayoutParams.WRAP_CONTENT;
    private static final ExecutorService WORKER = Executors.newSingleThreadExecutor();
    private static boolean relayChecked;
    private static final Locale RU = new Locale("ru", "RU");
    private LinearLayout body, results;
    private TextView phase, detail, thermal;
    private String output = Benchmark.REPORT;
    private ProgressBar progress;
    private Button start, agent, copy;
    private Button retry;
    private Switch local;
    private TextView delivery, disclosure;
    private SharedPreferences prefs;
    private boolean localRun, sending;
    private Benchmark current;
    private boolean auto;
    private int exact, count;

    private int dp(float n) { return Math.round(n * getResources().getDisplayMetrics().density); }

    private LinearLayout box(boolean horizontal) {
        LinearLayout view = new LinearLayout(this);
        view.setOrientation(horizontal ? LinearLayout.HORIZONTAL : LinearLayout.VERTICAL);
        if (horizontal) view.setGravity(Gravity.CENTER_VERTICAL);
        return view;
    }

    private GradientDrawable panel(int color, int radius) {
        GradientDrawable drawable = new GradientDrawable();
        drawable.setCornerRadius(dp(radius));
        drawable.setColor(color);
        return drawable;
    }

    private void add(LinearLayout parent, View child, int margin) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(FILL,AUTO);
        lp.topMargin = dp(margin);
        parent.addView(child,lp);
    }

    private void flexible(LinearLayout parent, View child, int left) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0,AUTO,1);
        lp.leftMargin = dp(left);
        parent.addView(child,lp);
    }

    private TextView label(String text, int size, int color, boolean bold) {
        TextView view = new TextView(this);
        view.setText(text);
        view.setTextColor(color);
        view.setTextSize(size);
        view.setIncludeFontPadding(false);
        view.setLineSpacing(dp(1),1);
        if (bold) view.setTypeface(Typeface.create("sans-serif-medium",Typeface.NORMAL));
        return view;
    }

    private TextView badge(String text, int color) {
        TextView view = label(text,12,color,true);
        view.setPadding(dp(10),dp(5),dp(10),dp(5));
        view.setBackground(panel(0x16ffffff,12));
        return view;
    }

    private static final class Waves extends View {
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path path = new Path();
        Waves(Context context) {
            super(context);
            paint.setStyle(Paint.Style.STROKE);
            paint.setStrokeWidth(5.2f);
            paint.setStrokeCap(Paint.Cap.ROUND);
            paint.setShader(new LinearGradient(8,12,56,54,new int[]{MINT,0xff28dfff,0xff8793ff},null,Shader.TileMode.CLAMP));
            for (int y = 28; y <= 50; y += 11) {
                path.moveTo(8,y);
                path.cubicTo(19,y,20,y-14,32,y-14);
                path.cubicTo(44,y-14,45,y,56,y);
            }
        }
        @Override protected void onDraw(Canvas canvas) {
            canvas.save();
            canvas.scale(getWidth()/64f,getHeight()/64f);
            canvas.drawPath(path,paint);
            canvas.restore();
        }
    }

    private Button action(String text, int bg, int fg) {
        Button button = new Button(this);
        button.setText(text);
        button.setTextColor(fg);
        button.setTextSize(16);
        button.setAllCaps(false);
        button.setMinHeight(dp(54));
        button.setMinWidth(0);
        button.setPadding(dp(9),dp(12),dp(9),dp(12));
        button.setBackground(new RippleDrawable(ColorStateList.valueOf(0x33ffffff),panel(bg,16),null));
        return button;
    }

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        auto = this instanceof DeviceRun && state == null && getIntent().getBooleanExtra("auto",false);
        prefs = getSharedPreferences("delivery", MODE_PRIVATE);
        // Read receipts once on the main thread before any run or network worker starts.
        boolean viaUsb = !relayChecked && Outbox.acceptRelay(prefs,getFilesDir());
        relayChecked = true;
        LinearLayout root = box(false);
        root.setBackgroundColor(NIGHT);
        if (Build.VERSION.SDK_INT >= 30) getWindow().setDecorFitsSystemWindows(false);
        root.setOnApplyWindowInsetsListener((v,insets) -> {
            if (Build.VERSION.SDK_INT >= 30) {
                android.graphics.Insets pad = insets.getInsets(android.view.WindowInsets.Type.systemBars()
                    | android.view.WindowInsets.Type.displayCutout());
                v.setPadding(pad.left,pad.top,pad.right,pad.bottom);
            }
            return insets;
        });
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        body = box(false);
        body.setPadding(dp(18),dp(14),dp(18),dp(24));
        scroll.addView(body,new ScrollView.LayoutParams(FILL,AUTO));
        root.addView(scroll,new LinearLayout.LayoutParams(FILL,0,1));
        LinearLayout header = box(true);
        header.addView(new Waves(this),dp(38),dp(38));
        flexible(header,label("Volna AI",22,WHITE,true),7);
        header.addView(badge(Benchmark.SIMULATED ? "Эмулятор" : "На устройстве",Benchmark.SIMULATED ? ALERT : MINT));
        add(body,header,0);

        LinearLayout card = box(false);
        card.setPadding(dp(18),dp(18),dp(18),dp(18));
        GradientDrawable gradient = new GradientDrawable(GradientDrawable.Orientation.TL_BR,
            new int[]{0xff193357,PANEL});
        gradient.setCornerRadius(dp(22));
        gradient.setStroke(dp(1),LINE);
        card.setBackground(gradient);
        String manufacturer = Build.MANUFACTURER;
        if (!manufacturer.isEmpty()) manufacturer = manufacturer.substring(0,1).toUpperCase(Locale.ROOT) + manufacturer.substring(1);
        add(card,label(manufacturer + " " + Build.MODEL,24,WHITE,true),0);
        String soc = Build.VERSION.SDK_INT >= 31 && !Build.UNKNOWN.equals(Build.SOC_MODEL)
            ? Build.SOC_MODEL : "ARM64";
        add(card,label("Android " + Build.VERSION.RELEASE + "  ·  " + soc + "  ·  CPU",14,MIST,false),6);
        View divider = new View(this);
        divider.setBackgroundColor(LINE);
        LinearLayout.LayoutParams line = new LinearLayout.LayoutParams(FILL,dp(1));
        line.topMargin = dp(16);
        card.addView(divider,line);
        phase = label("Готово к тесту",17,WHITE,true);
        phase.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        add(card,phase,15);
        progress = new ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal);
        progress.setProgressTintList(ColorStateList.valueOf(MINT));
        progress.setProgressBackgroundTintList(ColorStateList.valueOf(LINE));
        progress.setVisibility(View.GONE);
        add(card,progress,8);
        detail = label("LFM3-1.7B · Q4_0 · DFlash2",14,MIST,false);
        add(card,detail,7);
        thermal = label("Нагрев · " + Benchmark.thermal(this),14,MIST,true);
        add(card,thermal,12);
        add(body,card,18);

        local = new Switch(this);
        local.setText("Только локально");
        local.setTextColor(WHITE);
        local.setTextSize(16);
        local.setMinHeight(dp(48));
        local.setChecked(Benchmark.SIMULATED || prefs.getBoolean("local",false));
        local.setEnabled(!Benchmark.SIMULATED);
        add(body,local,8);
        disclosure = label("",14,MIST,false);
        add(body,disclosure,0);
        delivery = label(viaUsb ? "Сводка принята через USB." : "",14,MINT,true);
        delivery.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        add(body,delivery,6);
        retry = action("Повторить отправку",PANEL,MINT);
        retry.setOnClickListener(v -> submit(null));
        add(body,retry,8);
        local.setOnCheckedChangeListener((v,on) -> {
            prefs.edit().putBoolean("local",on).apply();
            refreshSharing();
        });
        refreshSharing();

        results = box(false);
        add(body,results,18);
        guide();

        LinearLayout bar = box(true);
        bar.setPadding(dp(18),dp(10),dp(18),dp(14));
        start = action("Полный тест",MINT,NIGHT);
        start.setOnClickListener(v -> {
            if (current != null) cancel(); else begin("paired",false);
        });
        flexible(bar,start,0);
        agent = action("Агент",PANEL,MINT);
        agent.setContentDescription("Четыре одиночные команды с паузами по 30 секунд");
        agent.setOnClickListener(v -> begin("agent",false));
        flexible(bar,agent,dp(8));
        copy = action("JSON",PANEL,MINT);
        copy.setContentDescription("Скопировать отчёт JSON");
        copy.setOnClickListener(v -> {
            try {
                String json = Benchmark.read(openFileInput(output));
                getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("Volna Lab",json));
                if (Build.VERSION.SDK_INT < 33) Toast.makeText(this,"Отчёт скопирован",Toast.LENGTH_SHORT).show();
            } catch (Exception e) { Toast.makeText(this,"Отчёт недоступен",Toast.LENGTH_SHORT).show(); }
        });
        copy.setVisibility(View.GONE);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(dp(76),AUTO);
        lp.leftMargin = dp(10);
        bar.addView(copy,lp);
        add(root,bar,0);
        setContentView(root);
        if (!auto) restore();
    }

    @Override protected void onResume() {
        super.onResume();
        thermal.setText("Нагрев · " + Benchmark.thermal(this));
        if (auto) { auto = false; begin(getIntent().getStringExtra("suite"),true); }
        else if (current == null && !Benchmark.ready(this)) {
            phase.setText("Нужны файлы LFM3");
            detail.setText("Установите модель, черновик и словарь с компьютера.");
        }
    }

    @Override protected void onPause() {
        if (current != null) cancel();
        super.onPause();
    }

    private void cancel() {
        current.stop();
        phase.setText("Завершаю запрос…");
        start.setText("Остановка…");
        start.setEnabled(false);
    }

    private void restore() {
        try {
            JSONObject report = null;
            for (String name : new String[]{Benchmark.REPORT, "agent.json"}) {
                if (!getFileStreamPath(name).isFile()) continue;
                JSONObject candidate = new JSONObject(Benchmark.read(openFileInput(name)));
                if (!"done".equals(candidate.getString("status")) || !Benchmark.DEVICE.equals(candidate.getString("hardware"))) continue;
                if (report == null || candidate.optDouble("started",0) > report.optDouble("started",0)) {
                    report = candidate;
                    output = name;
                }
            }
            if (report == null) return;
            JSONArray saved = report.getJSONArray("rows");
            for (int i = 0; i < saved.length(); i++) result(saved.getJSONObject(i));
            phase.setText("Последний завершённый тест");
            detail.setText(summary());
            copy.setVisibility(View.VISIBLE);
        } catch (Exception ignored) {
            // Missing or interrupted runs do not become completed comparisons.
        }
    }

    private String summary() {
        return (output.equals("agent.json") ? "Команды верны · " : "Совпало с Original · ") + exact + " из " + count;
    }

    private void refreshSharing() {
        boolean only = local.isChecked() || (current != null && localRun);
        disclosure.setText(only ? "Отчёт останется на телефоне." :
            "После теста на " + VolnaShare.HOST + " автоматически уйдут тип телефона, версия Android, параметры теста, скорость, результаты проверок и уровень нагрева. Без текстов и серийного номера.");
        int n = Outbox.count(prefs);
        retry.setText("Повторить отправку · осталось " + n);
        retry.setVisibility(!only && !sending && current == null && n > 0 ? View.VISIBLE : View.GONE);
    }

    private void submit(JSONObject report) {
        if (local.isChecked() || Benchmark.SIMULATED || sending || current != null) return;
        sending = true;
        local.setEnabled(false);
        start.setEnabled(false);
        agent.setEnabled(false);
        delivery.setTextColor(MIST);
        delivery.setText("Отправляем сводку…");
        refreshSharing();
        WORKER.execute(() -> {
            String outcome = Outbox.send(prefs,report);
            runOnUiThread(() -> {
                if (isDestroyed()) return;
                sending = false;
                local.setEnabled(true);
                start.setEnabled(true);
                agent.setEnabled(true);
                delivery.setTextColor(outcome == null ? MINT : ALERT);
                delivery.setText(outcome == null ? "Сводка принята сервером." : outcome);
                refreshSharing();
            });
        });
    }

    private void begin(String suite, boolean fromIntent) {
        if (current != null || sending) return;
        boolean reverse = fromIntent && getIntent().getBooleanExtra("reverse",false);
        boolean waitCool = !fromIntent || getIntent().getBooleanExtra("waitCool",true);
        int width = fromIntent ? getIntent().getIntExtra("tree",8) : 8;
        current = new Benchmark(this,this,suite,reverse,width,waitCool);
        localRun = local.isChecked() || "smoke".equals(suite) || width != 8
            || (fromIntent && getIntent().getBooleanExtra("local",false));
        delivery.setText("");
        refreshSharing();
        output = current.reportName();
        count = exact = 0;
        guide();
        start.setText("Остановить");
        agent.setVisibility(View.GONE);
        copy.setVisibility(View.GONE);
        phase.setText("Подготовка");
        progress.setProgress(0);
        progress.setVisibility(View.VISIBLE);
        detail.setText("Оставьте приложение на экране.");
        detail.setTextColor(MIST);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        WORKER.execute(current);
    }

    @Override public void update(String title, int percent, JSONObject row) {
        runOnUiThread(() -> {
            if (isDestroyed() || current == null) return;
            if (row != null) result(row);
            if (start.isEnabled()) phase.setText(title);
            thermal.setText("Нагрев · " + Benchmark.thermal(this));
            progress.setProgress(percent);
        });
    }

    @Override public void complete(String status, String error, JSONObject completed) {
        runOnUiThread(() -> {
            if (isDestroyed()) return;
            boolean cancelled = !start.isEnabled();
            current = null;
            getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            start.setEnabled(true);
            start.setText("Полный тест");
            agent.setVisibility(View.VISIBLE);
            thermal.setText("Нагрев · " + Benchmark.thermal(this));
            progress.setVisibility(View.GONE);
            refreshSharing();
            if ("done".equals(status)) {
                phase.setText("Тест завершён");
                detail.setText(summary());
                copy.setVisibility(View.VISIBLE);
                if (!localRun && !local.isChecked() && !cancelled && completed != null) {
                    submit(completed);
                } else {
                    delivery.setTextColor(MIST);
                    delivery.setText("Этот отчёт сохранён только на телефоне.");
                }
            } else {
                phase.setText("Тест прерван");
                detail.setTextColor(ALERT);
                detail.setText(error != null ? error : "Повторите тест, оставив приложение на экране.");
            }
        });
    }

    private void guide() {
        results.removeAllViews();
        add(results,label("Что измеряем",20,WHITE,true),0);
        note("Агент", "Четыре команды по одной. После каждой модель остаётся в памяти 30 секунд. Проверяем время ответа и нагрев.");
        note("Полный тест", "Сравниваем обычную и ускоренную генерацию на русском и английском. Перед длинными ответами делаем паузы для охлаждения.");
        note("Вызовы функций", "Модель готовит 5 запросов о прибытии машин и 4 о наличии товара. Команды не отправляются.");
        note("Проверка ответов", "Сверяем токены с Original. Для команд проверяем также имена функций и аргументы.");
        if (Benchmark.SIMULATED) add(results,label("Эмулятор предназначен для проверки работы приложения.",14,ALERT,false),14);
    }

    private void note(String title, String explanation) {
        LinearLayout row = box(true);
        TextView icon = badge(String.valueOf(results.getChildCount()),MINT);
        icon.setGravity(Gravity.CENTER);
        row.addView(icon,dp(34),dp(34));
        LinearLayout lines = box(false);
        add(lines,label(title,16,WHITE,true),0);
        add(lines,label(explanation,14,MIST,false),4);
        flexible(row,lines,13);
        add(results,row,16);
    }

    private void rate(LinearLayout card, String name, double value, double peak, int color) {
        LinearLayout row = box(true);
        row.addView(label(name,14,color,false),dp(78),AUTO);
        ProgressBar bar = new ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal);
        bar.setMax(1000);
        bar.setProgressTintList(ColorStateList.valueOf(color));
        bar.setProgressBackgroundTintList(ColorStateList.valueOf(LINE));
        bar.setProgress((int)Math.round(1000.0*value / Math.max(peak,0.01)));
        flexible(row,bar,4);
        TextView number = label(String.format(RU,"%.1f",value),15,color,true);
        number.setGravity(Gravity.END);
        row.addView(number,dp(68),AUTO);
        add(card,row,9);
    }

    private void result(JSONObject row) {
        if (output.equals("agent.json")) {
            if (count == 0) {
                results.removeAllViews();
                add(results,label("Одиночные команды",20,WHITE,true),0);
                add(results,label("Между запросами 30 секунд ожидания. Модель остаётся в памяти.",14,MIST,false),6);
            }
            count++;
            JSONObject m = row.optJSONObject("optimized");
            if (m == null) return;
            boolean ok = m.optBoolean("valid");
            if (ok) exact++;
            add(results,label(row.optString("label")+" · "+row.optString("lang"),16,WHITE,true),16);
            add(results,label(String.format(RU,"%.2f с · %s",m.optDouble("elapsedMS")/1000.0,
                    ok ? "Аргументы верны" : "Ошибка команды"),14,ok ? MINT : ALERT,true),4);
            return;
        }
        if (count == 0) {
            results.removeAllViews();
            add(results,label("Скорость генерации",20,WHITE,true),0);
            add(results,label("Токены в секунду после первого токена. Каждая пара имеет свою шкалу.",14,MIST,false),6);
        }
        count++;
        boolean same = row.optBoolean("exact");
        boolean tool = "Wide80".equals(row.optString("mode"));
        boolean stock = row.optString("id").contains("stock");
        JSONObject a = row.optJSONObject("baseline"), b = row.optJSONObject("optimized");
        if (a == null || b == null) return;
        boolean valid = !tool || (a.optBoolean("valid") && b.optBoolean("valid"));
        if (same && valid) exact++;
        LinearLayout card = box(false);
        card.setBackground(panel(PANEL,18));
        card.setPadding(dp(16),dp(16),dp(16),dp(16));
        LinearLayout title = box(true);
        flexible(title,label(row.optString("label"),17,WHITE,true),0);
        title.addView(badge(row.optString("lang"),MIST));
        double ratio = row.optDouble("speedup",0);
        boolean publish = same && valid && !Benchmark.SIMULATED && ratio > 0;
        if (publish) title.addView(label(String.format(RU,"  %.2f×",ratio),18,ratio >= 1 ? MINT : ALERT,true));
        add(card,title,0);
        if (tool) add(card,label(stock ? "4 вызова check_stock · товар, склад и партия" :
            "5 вызовов truck_eta · машина и склад",13,MIST,false),7);
        if (publish) {
            double orig = row.optDouble("original"), fast = row.optDouble("accelerated");
            double peak = Math.max(orig,fast);
            rate(card,"Original",orig,peak,MIST);
            rate(card,row.optString("mode"),fast,peak,MINT);
            add(card,label(String.format(RU,"Весь запрос · %.0f → %.0f мс",a.optDouble("elapsedMS"),b.optDouble("elapsedMS")),13,MIST,false),10);
        }
        String check = same ? "Совпало · " + b.optInt("tokens") + " токенов" :
            row.has("firstDifference") ? "Расхождение на токене " + row.optInt("firstDifference") : "Ответы различаются";
        if (!valid) check = "Ошибка в вызовах функций";
        else if (tool && same) check = "Токены и аргументы совпали";
        add(card,label(check,14,same && valid ? MINT : ALERT,true),10);
        add(results,card,13);
    }
}
