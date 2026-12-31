import Foundation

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
