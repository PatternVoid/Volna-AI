import Foundation
import Metal
import UIKit
import CryptoKit

struct Failure: LocalizedError {
    let reason: String
    init(_ text: String) { reason = text }
    var errorDescription: String? { reason }
}

struct TestCase: Decodable {
    let key, lang, prompt: String
    let tool: Bool

    // Check the response independently from the proposal builder. Only a
    // digest of the canonical reference is bundled, never a target sequence.
    let reference: String?
    func matches(_ text: String) throws -> Bool {
        guard let reference else { return false }
        let calls = try NSRegularExpression(pattern: #"<tool_call>\s*<function=([\w.-]+)>\s*((?:<parameter=[\w.-]+>\s*[\w.-]+\s*</parameter>\s*)+)</function>\s*</tool_call>"#)
        let fields = try NSRegularExpression(pattern: #"<parameter=([\w.-]+)>\s*([\w.-]+)\s*</parameter>"#)
        let s = text as NSString
        var offset = 0
        var lines = [String]()
        for call in calls.matches(in:text,range:NSRange(location:0,length:s.length)) {
            guard s.substring(with:NSRange(location:offset,length:call.range.location-offset)).allSatisfy({ $0.isWhitespace }) else { return false }
            var items = [String:String]()
            for field in fields.matches(in:text,range:call.range(at:2)) {
                let name = s.substring(with:field.range(at:1))
                guard items[name] == nil else { return false }
                items[name] = s.substring(with:field.range(at:2))
            }
            let parts = items.keys.sorted().map { $0 + "=" + items[$0]! }
            lines.append(([s.substring(with:call.range(at:1))]+parts).joined(separator:"|"))
            offset = NSMaxRange(call.range)
        }
        guard !lines.isEmpty, s.substring(from:offset).allSatisfy({ $0.isWhitespace }) else { return false }
        return SHA256.hash(data:Data(lines.joined(separator:"\n").utf8)).map { String(format:"%02x",$0) }.joined() == reference
    }

    // Only use the input schema and the identifiers in each user-supplied record.
    // The candidate is a guess. The target must verify every token.
    func plan() throws -> String {
        if !tool { return "" }
        struct Schema: Decodable {
            struct Args: Decodable { let required: [String] }
            let name: String
            let parameters: Args
        }
        let parts = prompt.components(separatedBy: "<tools>")
        guard parts.count == 2, let json = parts.last?.components(separatedBy: "</tools>").first,
              let request = prompt.components(separatedBy: "<|im_start|>user").last?.components(separatedBy: "<|im_end|>").first,
              let line = request.split(separator: "\n").last else { throw Failure("Нет схемы запроса.") }
        let schema = try JSONDecoder().decode(Schema.self, from: Data(json.utf8))
        let fields = schema.parameters.required
        let pattern = try NSRegularExpression(pattern: #"\b[A-Z]+[0-9]+\b"#)
        return try line.split(separator: ",").map { group in
            let s = String(group)
            let values = pattern.matches(in: s, range: NSRange(s.startIndex..., in: s)).compactMap { match in
                Range(match.range, in: s).map { String(s[$0]) }
            }
            guard fields.count == values.count else { throw Failure("Проверьте поля запроса.") }
            let pairs = zip(fields,values).map { "<parameter=\($0)>\n\($1)\n</parameter>\n" }.joined()
            return "<tool_call>\n<function=\(schema.name)>\n\(pairs)</function>\n</tool_call>"
        }.joined(separator: "\n\n")
    }
}

struct Reply: Decodable {
    struct Pass: Decodable { let source: String; let width, accepted: Int }
    let tokens, prompt_ids: [Int]
    let text, stop: String
    let total_ms, ttft_ms: Double
    let passes: [Pass]
    let gpu: String?
    let gpu_verified: Bool
    let gpu_layers, total_layers: Int
}

struct Measurement: Codable {
    let tokens: Int
    let decodeMS, ttftMS, elapsedMS: Double
    let reason, thermalStart, thermalEnd: String
    let verificationPasses, steps: Int
    let maxWidth, accepted, gpuLayers, totalLayers: Int
    let valid: Bool?
    var speed: Double { 1000 * Double(tokens-1) / decodeMS }
}

struct BenchRow: Codable, Identifiable {
    let id, label, lang, mode: String
    let baseline, optimized: Measurement
    let exact: Bool
    let firstDifference: Int?
    let original, accelerated: Double
    let speedup: Double?
    var count: Int { optimized.tokens }
    var baselineMS: Double { baseline.elapsedMS }
    var acceleratedMS: Double { optimized.elapsedMS }
}

struct Report: Codable {
    var started = Date().timeIntervalSince1970
    let hardware, os: String
    let simulated: Bool
    let backend, suite: String
    let reverse: Bool
    let treeWidth: Int
    var status: String
    var rows: [BenchRow] = []
    var error: String?
}

let documents = URL.documentsDirectory
let names = ModelFiles.assets.map { $0.name }
func thermalState() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: return "норма"
    case .fair: return "умеренный"
    case .serious: return "высокий"
    case .critical: return "критический"
    @unknown default: return "неизвестно"
    }
}

final class StopFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var stopped = false
    func cancel() { lock.lock(); stopped = true; lock.unlock() }
    private func checkCancellation() throws {
        lock.lock(); let shouldStop = stopped; lock.unlock()
        if shouldStop { throw CancellationError() }
    }
    func waitForCooling() throws {
        // No model load or GPU work in this phase. Bound the wait and
        // allow cancellation even if the operating system stays hot.
        var fairSeconds = 0
        for _ in 0..<150 {
            try checkCancellation()
            let state = ProcessInfo.processInfo.thermalState
            if state == .nominal || (state == .fair && fairSeconds >= 45) { return }
            fairSeconds = state == .fair ? fairSeconds+1 : 0
            Thread.sleep(forTimeInterval:1)
        }
        throw Failure("Устройство ещё не остыло. Тест не запущен.")
    }
    func check() throws {
        try checkCancellation()
        if ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue {
            throw Failure("Высокий нагрев. Дайте устройству остыть.")
        }
    }
}

private func logStep(_ stage: String) {
    fputs("VOLNA \(stage)\n", stderr)
    try? stage.write(to: documents.appendingPathComponent("last-stage.txt"), atomically: true, encoding: .utf8)
}

final class Runner {
    private var treeWidth = 8
    let flag: StopFlag
    private var engine: UnsafeMutableRawPointer?
    init(_ f: StopFlag) { flag = f }
    private func failure() -> Failure {
        Failure(volna_error().map { String(cString:$0) } ?? "Ошибка движка Volna")
    }
    static func available() -> Bool { ModelFiles.available }
    func run(_ report: inout Report, progress: (String,Double,[BenchRow]) -> Void) throws {
        treeWidth = report.treeWidth
        try flag.check()
        guard Self.available() else { throw Failure("Файлы LFM3 ещё не установлены.") }
        progress("Проверяю файлы модели",0,[])
        logStep("Checking files")
        try ModelFiles.prepare(flag)
        progress("Загружаю модель",0,[])
        let paths = names.map { documents.appendingPathComponent($0).path }
        logStep("Loading \(report.backend)")
        let start = ProcessInfo.processInfo.systemUptime
        guard let handle = volna_create(paths[0],paths[1],paths[2],2048,3) else { throw failure() }
        engine = handle
        defer { volna_destroy(handle); engine = nil }
        logStep("Ready in \(ProcessInfo.processInfo.systemUptime - start) seconds")
        let data = try Data(contentsOf: Bundle.main.url(forResource:"prompts",withExtension:"json")!)
        var cases = try JSONDecoder().decode([TestCase].self,from:data)
        let smoke = report.suite == "smoke"
        if smoke { cases = cases.filter { ["prose_ru","en_check_stock"].contains($0.key) } }
        if report.suite == "tools" { cases = cases.filter { $0.tool } }
        if report.suite == "text" { cases = cases.filter { !$0.tool } }
        guard !cases.isEmpty else { throw Failure("Нет заданий.") }
        if report.reverse { cases.reverse() }
        let modes = Set(cases.map { $0.tool ? 2 : 1 })
        for mode in [0,1,2] where mode == 0 || modes.contains(mode) {
            try flag.check()
            let item = cases.first(where: { $0.tool == (mode == 2) }) ?? cases[0]
            progress("Прогрев · "+["Original","Flow","Wide80"][mode],0,[])
            logStep("Warmup \(mode)")
            _ = try generate(item, mode:mode, cap:mode == 2 ? 81 : 24)
        }
        for (i,item) in cases.enumerated() {
            let fast = item.tool ? 2 : 1
            let menu = ["Original","Flow","Wide80"]
            var pair = [Int:(Reply,Measurement)]()
            let task = item.tool ? (item.key.contains("stock") ? "Наличие товара" : "Время прибытия машин") : "Текст"
            let originalFirst = (i % 2 == 0) != (report.reverse && cases.count % 2 == 1)
            for (j,mode) in (originalFirst ? [0,fast] : [fast,0]).enumerated() {
                try flag.check()
                let title = "\(task) · \(item.lang) · \(menu[mode])"
                progress(title,Double(2*i+j)/Double(2*cases.count),report.rows)
                logStep("Run \(item.key) \(mode)")
                pair[mode] = try autoreleasepool { try generate(item,mode:mode,cap:item.tool ? 320 : (smoke ? 40 : 192)) }
                // A suspended app can resume in the middle of a measurement.
                // Never count that wall-clock pause as decode time.
                try flag.check()
            }
            let (a,orig) = pair[0]!, (b,opt) = pair[fast]!
            let equal = a.prompt_ids == b.prompt_ids && a.tokens == b.tokens && a.stop == b.stop
            let comparable = !report.simulated && equal && orig.valid != false && opt.valid != false
            let different = zip(a.tokens,b.tokens).enumerated().first { $0.element.0 != $0.element.1 }?.offset
                ?? (a.tokens.count != b.tokens.count ? min(a.tokens.count,b.tokens.count) : nil)
            let row = BenchRow(id:item.key,label:task,lang:item.lang,mode:menu[fast],
                               baseline:orig,optimized:opt,exact:equal,firstDifference:different.map { $0+1 },
                               original:orig.speed,accelerated:opt.speed,speedup:comparable ? opt.speed/orig.speed : nil)
            report.rows.append(row)
            try Self.save(report)
            logStep("Pair \(item.key) \(orig.speed) -> \(opt.speed) exact=\(equal) passes=\(opt.verificationPasses)")
        }
    }

    func generate(_ item: TestCase, mode: Int, cap: Int) throws -> (Reply,Measurement) {
        let before = thermalState()
        let start = ProcessInfo.processInfo.systemUptime
        let plan = mode == 2 ? try item.plan() : ""
        guard let raw = volna_generate(engine,item.prompt,plan,Int32(mode),Int32(cap),Int32(treeWidth)) else { throw failure() }
        let ms = (ProcessInfo.processInfo.systemUptime - start)*1000
        let reply = try JSONDecoder().decode(Reply.self,from:Data(bytes:raw,count:strlen(raw)))
        #if !targetEnvironment(simulator)
        guard reply.gpu_verified, reply.gpu == MTLCreateSystemDefaultDevice()?.name else {
            throw Failure("Не удалось подтвердить загрузку обеих моделей на Metal.")
        }
        #endif
        guard reply.total_ms > reply.ttft_ms, reply.tokens.count > 1, reply.tokens.count <= cap else {
            throw Failure("Недостаточно токенов для измерения скорости.")
        }
        let checks = reply.passes.filter { $0.source == (mode == 1 ? "tree" : "schema") && $0.width > 1 }
        let used = checks.count
        if mode > 0 && used == 0 { throw Failure("Движок не задействовал ускорение для \(item.key).") }
        let maxWidth = checks.map(\.width).max() ?? 1
        if mode == 2 && cap >= 160 && maxWidth != 80 { throw Failure("Не удалось проверить блок из 80 токенов.") }
        let valid: Bool?
        if item.tool { valid = try item.matches(reply.text) && reply.stop == "eos" }
        else { valid = nil }
        let sample = Measurement(tokens:reply.tokens.count,decodeMS:reply.total_ms-reply.ttft_ms,
                                 ttftMS:reply.ttft_ms,elapsedMS:ms,reason:reply.stop,
                                 thermalStart:before,thermalEnd:thermalState(),verificationPasses:used,
                                 steps:reply.passes.count,maxWidth:maxWidth,accepted:checks.reduce(0) { $0 + $1.accepted },
                                 gpuLayers:reply.gpu_layers,totalLayers:reply.total_layers,valid:valid)
        return (reply,sample)
    }
    static func previous() -> Report? {
        let url = documents.appendingPathComponent("volna.json")
        guard (1...262144).contains(ModelFiles.size(url)),
              let data = try? Data(contentsOf:url),
              let report = try? JSONDecoder().decode(Report.self,from:data),
              report.rows.count <= 6, Set(report.rows.map(\.id)).count == report.rows.count else { return nil }
        return report
    }
    static func save(_ report: Report) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted,.sortedKeys]
        try encoder.encode(report).write(to:documents.appendingPathComponent("volna.json"),options:.atomic)
    }
}
