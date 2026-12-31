import Foundation
import CryptoKit

// Only the three stock assets pinned for this experiment are accepted.
enum ModelFiles {
    static let assets: [(name: String, bytes: Int, digest: String)] = [
        ("LFM3-1.7B-QAD-Q4_0.gguf",1049615680,"43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452"),
        ("LFM3-1.7B-DFlash2-Q4_0.gguf",231948000,"21f902addbb3c402f022a63fc2b06f94393eccc091de3c9da7f61451ddd63707"),
        ("24576.ids",98304,"2481207881e6dcc9855f1acd8e7b45291d68abbe15387b4c1892ed9e677b90ac")
    ]
    static func size(_ url: URL) -> Int {
        guard let item = try? url.resourceValues(forKeys:[.isRegularFileKey,.isSymbolicLinkKey,.fileSizeKey]),
              item.isRegularFile == true, item.isSymbolicLink == false else { return 0 }
        return item.fileSize ?? 0
    }

    static var available: Bool {
        assets.allSatisfy { entry in
            let url = documents.appendingPathComponent(entry.name)
            let bytes = size(url)
            return bytes == entry.bytes || (bytes > 0 && bytes < entry.bytes &&
                size(url.appendingPathExtension("tail")) == entry.bytes - bytes)
        }
    }

    // CoreDevice can finish an earlier transfer after the Mac times out.
    // Remove our staging file only when it is a byte-for-byte duplicate.
    private static func isRedundant(_ tail: URL, of file: URL) throws -> Bool {
        let bytes = size(tail), full = size(file)
        guard bytes > 0 && bytes < full else { return false }
        let source = try FileHandle(forReadingFrom:file)
        defer { try? source.close() }
        let part = try FileHandle(forReadingFrom:tail)
        defer { try? part.close() }
        try source.seek(toOffset:UInt64(full-bytes))
        var count = 0
        while let block = try part.read(upToCount:1048576), !block.isEmpty {
            guard try source.read(upToCount:block.count) == block else { return false }
            count += block.count
        }
        return count == bytes && size(tail) == bytes
    }

    // Stream the hash outside the timed section. An interrupted Wi-Fi transfer
    // can be completed by supplying only the remaining bytes as <name>.tail.
    static func prepare(_ flag: StopFlag) throws {
        for entry in assets {
            var url = documents.appendingPathComponent(entry.name)
            let partial = size(url) != entry.bytes
            let tail = url.appendingPathExtension("tail")
            let temp = documents.appendingPathComponent(".assembling-" + UUID().uuidString)
            var output: FileHandle?
            if partial {
                guard FileManager.default.createFile(atPath:temp.path,contents:nil) else {
                    throw Failure("Не удалось создать файл модели.")
                }
                output = try FileHandle(forWritingTo:temp)
            }
            defer {
                try? output?.close()
                if partial { try? FileManager.default.removeItem(at:temp) }
            }
            var hash = SHA256()
            for source in partial ? [url,tail] : [url] {
                let handle = try FileHandle(forReadingFrom:source)
                defer { try? handle.close() }
                while let block = try handle.read(upToCount:4*1024*1024), !block.isEmpty {
                    try flag.check()
                    hash.update(data:block)
                    try output?.write(contentsOf:block)
                }
            }
            let digest = hash.finalize().map { String(format:"%02x",$0) }.joined()
            guard digest == entry.digest else { throw Failure("Проверьте файл " + entry.name + " · SHA-256 не совпадает.") }
            if partial {
                try output?.close()
                output = nil
                _ = try FileManager.default.replaceItemAt(url,withItemAt:temp,options:.usingNewMetadataOnly)
                try? FileManager.default.removeItem(at:tail)
            } else if (try? isRedundant(tail,of:url)) == true {
                try? FileManager.default.removeItem(at:tail)
            }
            var metadata = URLResourceValues()
            metadata.isExcludedFromBackup = true
            try? url.setResourceValues(metadata)
        }
    }
}
