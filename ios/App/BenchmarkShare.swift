import CryptoKit
import Foundation

// The receipt covers the exact canonical bytes. All wire values are ASCII,
// integers or booleans. No user-visible names, timestamps or generated text.
struct MobileSummary: Codable, Equatable {
    struct Row: Codable, Equatable {
        let id: String
        let a, b: [Int]
        let exact, valid: Bool
    }

    let `protocol`, platform, config, device, suite: String
    let os: Int
    let reverse: Bool
    let rows: [Row]

    enum Problem: Error { case invalid, reply }

    private static let texts = ["prose_ru", "prose_en"]
    private static let tools = ["ru_truck_eta", "en_truck_eta", "ru_check_stock", "en_check_stock"]

    static func modelCode() -> String {
        var info = utsname()
        uname(&info)
        let code = withUnsafeBytes(of:info.machine) { String(decoding:$0.prefix(while: { $0 != 0 }), as:UTF8.self) }
        if deviceAllowed(code) { return code }
        return code.hasPrefix("iPad") ? "iPad" : "iPhone"
    }

    private static func deviceAllowed(_ code: String) -> Bool {
        code.wholeMatch(of: #/(?:iPhone|iPad)(?:[1-9][0-9]?,[1-9][0-9]?)?/#) != nil
    }

    private static func thermal(_ label: String) -> Int {
        ["норма":0, "умеренный":1, "высокий":2, "критический":3][label] ?? -1
    }

    private static func metrics(_ m: Measurement) throws -> [Int] {
        guard m.gpuLayers > 0, m.gpuLayers == m.totalLayers, m.decodeMS > 0,
              m.decodeMS < m.elapsedMS, m.elapsedMS < 3_600_000 else { throw Problem.invalid }
        return [m.tokens, Int((m.decodeMS*1000).rounded()), Int((m.elapsedMS*1000).rounded()),
                thermal(m.thermalStart), thermal(m.thermalEnd)]
    }

    init(_ report: Report, modelCode: String = Self.modelCode()) throws {
        guard report.status == "done", report.error == nil, !report.simulated,
              report.treeWidth == 8, let major = Int(report.os.prefix(while: { $0 != "." })) else {
            throw Problem.invalid
        }
        self.protocol = "volna-mobile-v1"
        platform = "ios"
        config = "metal"
        device = modelCode
        os = major
        suite = report.suite
        reverse = report.reverse
        rows = try report.rows.map { item in
            let tool = Self.tools.contains(item.id)
            guard item.mode == (tool ? "Wide80" : "Flow"),
                  item.baseline.maxWidth == 1, item.baseline.verificationPasses == 0,
                  item.optimized.maxWidth == (tool ? 80 : 8), item.optimized.verificationPasses > 0 else {
                throw Problem.invalid
            }
            return Row(id:item.id, a:try Self.metrics(item.baseline), b:try Self.metrics(item.optimized),
                       exact:item.exact, valid:!tool || (item.baseline.valid == true && item.optimized.valid == true))
        }
        try validate()
    }

    // Validate cached summaries too, before any network activity.
    private func validate() throws {
        let keys: [String]
        switch suite {
        case "paired": keys = Self.texts + Self.tools
        case "text": keys = Self.texts
        case "tools": keys = Self.tools
        default: throw Problem.invalid
        }
        guard self.protocol == "volna-mobile-v1", platform == "ios", config == "metal",
              Self.deviceAllowed(device), (17...99).contains(os),
              rows.map({ $0.id }) == (reverse ? Array(keys.reversed()) : keys) else { throw Problem.invalid }
        for row in rows {
            let text = Self.texts.contains(row.id)
            for values in [row.a, row.b] {
                guard values.count == 5, (2...(text ? 192 : 320)).contains(values[0]),
                      values[1] > 0, values[1] < values[2], values[2] <= 3_600_000_000,
                      (-1...3).contains(values[3]), (-1...3).contains(values[4]) else { throw Problem.invalid }
            }
            guard (!text || row.valid), !row.exact || row.a[0] == row.b[0] else { throw Problem.invalid }
        }
    }

    func encoded() throws -> Data {
        try validate()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(self)
    }
}

private final class NoRedirect: NSObject, URLSessionTaskDelegate {
    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
                    completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}

enum BenchmarkShare {
    typealias Transport = (URLRequest) async throws -> (Int, Data)
    private static func post(_ request: URLRequest) async throws -> (Int, Data) {
        let config = URLSessionConfiguration.ephemeral
        config.httpCookieStorage = nil
        config.httpShouldSetCookies = false
        config.urlCredentialStorage = nil
        config.urlCache = nil
        config.timeoutIntervalForResource = 18
        let session = URLSession(configuration:config, delegate:NoRedirect(), delegateQueue:nil)
        defer { session.invalidateAndCancel() }
        let (bytes,response) = try await session.bytes(for:request)
        guard let http = response as? HTTPURLResponse else { throw MobileSummary.Problem.reply }
        var data = Data()
        for try await byte in bytes {
            guard data.count < 1024 else { throw MobileSummary.Problem.reply }
            data.append(byte)
        }
        return (http.statusCode,data)
    }

    private static func request(_ path: String, _ data: Data, ticket: String? = nil) -> URLRequest {
        var req = URLRequest(url:URL(string:"https://volna.patternvo.id/v1/"+path)!, timeoutInterval:12)
        req.httpMethod = "POST"
        req.httpBody = data
        req.setValue("application/json", forHTTPHeaderField:"Content-Type")
        req.setValue("VolnaLab-iOS/1", forHTTPHeaderField:"User-Agent")
        if let ticket { req.setValue(ticket, forHTTPHeaderField:"X-Volna-Ticket") }
        return req
    }

    static func send(_ summary: MobileSummary, via transport: Transport = post) async throws {
        let body = try summary.encoded()
        let digest = SHA256.hash(data:body).map { String(format:"%02x",$0) }.joined()
        let decoder = JSONDecoder()
        let challenge = try JSONEncoder().encode(["sha256":digest])
        let (status,raw) = try await transport(request("challenge", challenge))
        guard status == 200, raw.count <= 1024,
              let reply = try? decoder.decode([String:String].self,from:raw), reply.count == 1,
              let ticket = reply["ticket"], ticket.wholeMatch(of: #/[a-f0-9]{96}/#) != nil else {
            throw MobileSummary.Problem.reply
        }
        let (code,receipt) = try await transport(request("results",body,ticket:ticket))
        guard [200,201].contains(code), receipt.count <= 1024,
              try decoder.decode([String:String].self,from:receipt) == ["id":digest] else {
            throw MobileSummary.Problem.reply
        }
    }
}
