import SwiftUI
import Metal

@main
struct VolnaApp: App {
    @StateObject private var model = BenchmarkModel()
    @Environment(\.scenePhase) private var scenePhase
    var body: some Scene {
        WindowGroup {
            Dashboard(model:model)
                .preferredColorScheme(.dark)
                .onAppear { model.activate() }
                .onReceive(NotificationCenter.default.publisher(for:ProcessInfo.thermalStateDidChangeNotification)) { _ in
                    model.thermal = thermalState()
                }
                .onChange(of:scenePhase) { _,phase in
                    if phase == .active { model.activate() }
                    if phase != .active && model.running { model.stop() }
                }
        }
    }
}

@MainActor final class BenchmarkModel: ObservableObject {
    #if targetEnvironment(simulator)
    let simulated = true
    let device = "Симулятор iPhone"
    let backend = "CPU · проверка логики"
    #else
    let simulated = false
    let device: String = {
        let code = MobileSummary.modelCode()
        return code == "iPhone16,1" ? "iPhone 15 Pro" : UIDevice.current.model
    }()
    let backend = MTLCreateSystemDefaultDevice()?.name ?? "Metal недоступен"
    #endif
    @Published var phase = "Подготовка"
    @Published var detail = ""
    @Published var progress = 0.0
    @Published var running = false
    @Published var ready = false
    @Published var stopping = false
    @Published var rows = [BenchRow]()
    @Published var error: String?
    @Published var reportURL: URL?
    @Published var thermal = thermalState()
    @Published var sending = false
    @Published var delivery = ""
    @Published var localOnly = UserDefaults.standard.bool(forKey:"benchmark.localOnly") {
        didSet {
            UserDefaults.standard.set(localOnly,forKey:"benchmark.localOnly")
            if localOnly { pending.removeAll() }
            delivery = ""
        }
    }
    private static let pendingKey = "benchmark.pending.v1"
    @Published private(set) var pending: [MobileSummary] = {
        guard let data = UserDefaults.standard.data(forKey:BenchmarkModel.pendingKey),
              let saved = try? JSONDecoder().decode([MobileSummary].self,from:data),
              saved.count <= 8 else { return [] }
        return saved.filter { $0.device == MobileSummary.modelCode() && (try? $0.encoded()) != nil }
    }() {
        didSet { UserDefaults.standard.set(try? JSONEncoder().encode(pending),forKey:Self.pendingKey) }
    }
    var forcedLocal: Bool {
        simulated || ["--local","--smoke","--tree15","--adaptive"].contains(where:arguments.contains)
    }
    func retry() {
        if let summary = pending.first { send(summary) }
    }
    private func send(_ summary: MobileSummary) {
        guard !forcedLocal && !localOnly && !sending && !running else { return }
        if !pending.contains(summary) { pending = Array((pending + [summary]).suffix(8)) }
        sending = true
        delivery = "Отправляю сводку…"
        Task {
            defer { sending = false }
            do {
                try await BenchmarkShare.send(summary)
                pending.removeAll { $0 == summary }
                delivery = "Сервер принял сводку."
            } catch {
                delivery = "Нет подтверждения от сервера. Отчёт сохранён на устройстве."
            }
        }
    }
    private var flag = StopFlag()
    private var hasStarted = false
    private var arguments: [String] { ProcessInfo.processInfo.arguments }
    func activate() {
        guard !running else { return }
        ready = Runner.available()
        if !hasStarted {
            phase = ready ? "Готово к тесту" : "Нужны файлы LFM3"
            detail = ready ? "LFM3-1.7B · Q4_0 · DFlash2" : "Установите модель, черновик и таблицу токенов с Mac."
            if ready && arguments.contains("--auto") {
                start()
            } else if ready, let previous = Runner.previous(), previous.status == "done",
                      previous.hardware == device, previous.backend == backend, previous.simulated == simulated {
                hasStarted = true
                finish(previous)
                phase = "Последний тест"
            }
        }
    }
    func stop() { flag.cancel(); stopping = true; phase = "Завершаю запрос" }
    func start() {
        guard !running && !sending && ready else { return }
        hasStarted = true
        running = true
        stopping = false
        rows.removeAll()
        error = nil
        reportURL = nil
        delivery = ""
        flag = StopFlag()
        progress = 0
        phase = "Загружаю LFM3"
        detail = "Первый запуск Metal может занять больше времени."
        UIApplication.shared.isIdleTimerDisabled = true
        let suite = ["smoke","tools","text"].first { arguments.contains("--"+$0) } ?? "paired"
        let width = arguments.contains("--tree15") ? 15 : arguments.contains("--adaptive") ? 0 : 8
        let test = Report(hardware:device,os:UIDevice.current.systemVersion,simulated:simulated,
                          backend:backend,suite:suite,reverse:arguments.contains("--reverse"),
                          treeWidth:width,status:"running")
        let stopFlag = flag
        let waitForCooling = arguments.contains("--wait-cool")
        DispatchQueue.global(qos:.userInitiated).async {
            var report = test
            do {
                try Runner.save(report)
                if waitForCooling && ProcessInfo.processInfo.thermalState != .nominal {
                    DispatchQueue.main.async {
                        self.phase = "Жду охлаждения"
                        self.detail = "Модель пока не запущена. Тест начнётся после снижения нагрева."
                    }
                    try stopFlag.waitForCooling()
                }
                try Runner(stopFlag).run(&report) { phase,value,partial in
                    DispatchQueue.main.async {
                        if !self.stopping { self.phase = phase }
                        self.detail = "LFM3-1.7B · Q4_0 · DFlash2"
                        self.progress = value
                        self.rows = partial
                        self.thermal = thermalState()
                    }
                }
                report.status = "done"
            } catch is CancellationError { report.status = "stopped" }
              catch { report.status = "failed"; report.error = error.localizedDescription }
            do { try Runner.save(report) } catch { report.error = error.localizedDescription }
            let finished = report
            DispatchQueue.main.async { self.finish(finished, fresh:true) }
        }
    }
    private func finish(_ report: Report, fresh: Bool = false) {
        let share = fresh && !stopping && !forcedLocal && !localOnly &&
            report.status == "done" && report.error == nil
        UIApplication.shared.isIdleTimerDisabled = false
        self.rows = report.rows
        self.thermal = thermalState()
        self.error = report.error
        let ok = rows.filter { $0.exact }.count
        if report.status == "done" { progress = 1 }
        phase = report.status == "done" ? "Тест завершён" : (report.status == "stopped" ? "Тест прерван" : "Ошибка")
        detail = rows.isEmpty ? "" : "Совпало с Original · \(ok) из \(rows.count)"
        if report.status == "stopped" { detail = "Повторите тест, оставив приложение на экране." }
        running = false
        stopping = false
        reportURL = documents.appendingPathComponent("volna.json")
        if share {
            if let summary = try? MobileSummary(report) { send(summary) }
            else { delivery = "Сводка не прошла проверку. Отчёт остался на устройстве." }
        }
    }
}
