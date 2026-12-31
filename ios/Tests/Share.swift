// Build on macOS with Report.swift and BenchmarkShare.swift. No real URLSession calls.
import CryptoKit
import Foundation

@main
enum ShareTests {
    static func main() async throws {
        let input = URL(fileURLWithPath:CommandLine.arguments[1])
        var fixture = try JSONSerialization.jsonObject(with:Data(contentsOf:input)) as! [String:Any]
        fixture["started"] = 12_345.67
        fixture["hardware"] = "PRIVATE"
        let raw = try JSONSerialization.data(withJSONObject:fixture)
        let report = try JSONDecoder().decode(Report.self,from:raw)
        let model = "iPhone16,1"
        let summary = try MobileSummary(report,modelCode:model)
        let body = try summary.encoded()
        if CommandLine.arguments.count == 3 {
            try body.write(to:URL(fileURLWithPath:CommandLine.arguments[2]))
        }
        let string = String(decoding:body,as:UTF8.self)
        precondition(!string.contains("PRIVATE") && !string.contains("12345.67"))
        precondition(!string.contains("started") && !string.contains("label"))
        precondition(string.utf8.allSatisfy { $0 < 128 } && body.count < 8192)
        precondition(summary.rows.count == 6 && summary.rows.allSatisfy { $0.exact && $0.valid })
        precondition(summary.rows[0].a == [192,5162127,5450350,1,1])
        precondition(summary.rows[0].b == [192,3149994,3448532,1,1])
        for (field,value) in [("status","failed" as Any),("status","running"),("status","stopped"),
                              ("suite","smoke"),("treeWidth",0),("treeWidth",15),("simulated",true),
                              ("rows",[] as [Any]),("reverse",true),("error","save failed")] {
            var invalid = fixture
            invalid[field] = value
            let modified = try JSONDecoder().decode(Report.self,from:JSONSerialization.data(withJSONObject:invalid))
            precondition((try? MobileSummary(modified,modelCode:model)) == nil)
        }
        precondition((try? MobileSummary(report,modelCode:"Personal iPhone")) == nil)
        let ticket = String(repeating:"a",count:96)
        let digest = SHA256.hash(data:body).map { String(format:"%02x",$0) }.joined()
        for status in [200,201,403,429,503] {
            var calls = 0
            do {
                try await BenchmarkShare.send(summary) { req in
                    calls += 1
                    precondition(req.httpMethod == "POST" && req.value(forHTTPHeaderField:"Content-Type") == "application/json")
                    if calls == 1 {
                        precondition(req.url?.absoluteString == "https://volna.patternvo.id/v1/challenge")
                        let sent = try JSONDecoder().decode([String:String].self,from:req.httpBody!)
                        precondition(sent == ["sha256":digest])
                        return (200,try JSONEncoder().encode(["ticket":ticket]))
                    }
                    precondition(req.url?.absoluteString == "https://volna.patternvo.id/v1/results")
                    precondition(req.value(forHTTPHeaderField:"X-Volna-Ticket") == ticket && req.httpBody == body)
                    return (status,try JSONEncoder().encode(["id":digest]))
                }
                precondition([200,201].contains(status))
            } catch { precondition(status > 201) }
            precondition(calls == 2)
        }
        for wrongTicket in [true,false] {
            var calls = 0
            do {
                try await BenchmarkShare.send(summary) { _ in
                    calls += 1
                    let reply = calls == 1 ? ["ticket":wrongTicket ? "invalid" : ticket] : ["id":"invalid"]
                    return (200,try JSONEncoder().encode(reply))
                }
                fatalError("unexpected upload success")
            } catch { precondition(calls == (wrongTicket ? 1 : 2)) }
        }
        print("Validated iOS benchmark summary, privacy filters, tickets and offline errors.")
    }
}
