import Foundation

struct HotkeyConfig: Equatable {
    var keyCode: Int
    var keyName: String
    var mode: String // "hold"

    init(keyCode: Int = 61, keyName: String = "", mode: String = "hold") {
        self.keyCode = keyCode
        self.keyName = keyName.isEmpty ? HotkeyKeys.name(for: keyCode) : keyName
        self.mode = mode
    }

    static let defaultHotkey = HotkeyConfig()
}

/// Reads/writes `[hotkey]` in `~/.kino/config.toml` (`KINO_HOME` override),
/// surgically: other sections are preserved byte-for-byte.
struct ConfigStore {
    let fileURL: URL

    static var kinoHome: URL {
        if let home = ProcessInfo.processInfo.environment["KINO_HOME"], !home.isEmpty {
            return URL(fileURLWithPath: (home as NSString).expandingTildeInPath)
        }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".kino")
    }

    static var defaultFileURL: URL { kinoHome.appendingPathComponent("config.toml") }

    init(fileURL: URL = ConfigStore.defaultFileURL) { self.fileURL = fileURL }

    func loadHotkey() -> HotkeyConfig {
        guard let content = try? String(contentsOf: fileURL, encoding: .utf8) else {
            return .defaultHotkey
        }
        return Self.parseHotkey(content)
    }

    func saveHotkey(_ hotkey: HotkeyConfig) throws {
        try FileManager.default.createDirectory(
            at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        let content = (try? String(contentsOf: fileURL, encoding: .utf8))
            .map { Self.updatedToml($0, hotkey: hotkey) } ?? Self.defaultToml(hotkey: hotkey)
        try content.write(to: fileURL, atomically: true, encoding: .utf8)
    }

    private static let hotkeyHeaderRegex = try! NSRegularExpression(pattern: #"^\s*\[\s*hotkey\s*\]\s*(#.*)?$"#)

    static func isHotkeyHeader(_ line: String) -> Bool {
        hotkeyHeaderRegex.firstMatch(in: line, range: NSRange(line.startIndex..., in: line)) != nil
    }

    static func parseHotkey(_ content: String) -> HotkeyConfig {
        var code = 61, name = "", mode = "hold"
        var inHotkey = false
        for raw in content.components(separatedBy: "\n") {
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("[") { inHotkey = Self.isHotkeyHeader(line); continue }
            guard inHotkey, let eq = line.firstIndex(of: "=") else { continue }
            let key = line[..<eq].trimmingCharacters(in: .whitespaces)
            let value = line[line.index(after: eq)...]
                .trimmingCharacters(in: .whitespaces)
                .trimmingCharacters(in: CharacterSet(charactersIn: "\""))
            switch key {
            case "key_code": code = Int(value) ?? code
            case "key_name": name = value
            case "mode": mode = value
            default: break
            }
        }
        return HotkeyConfig(keyCode: code, keyName: name, mode: mode)
    }

    static func updatedToml(_ content: String, hotkey: HotkeyConfig) -> String {
        let lines = content.isEmpty ? [] : content.components(separatedBy: "\n")
        let wanted: [(String, String)] = [
            ("key_code", "\(hotkey.keyCode)"),
            ("key_name", "\"\(hotkey.keyName)\""),
            ("mode", "\"\(hotkey.mode)\""),
        ]
        guard let start = lines.firstIndex(where: { Self.isHotkeyHeader($0) }) else {
            var out = content
            if !out.isEmpty && !out.hasSuffix("\n") { out += "\n" }
            out += "\n[hotkey]\n" + wanted.map { "\($0.0) = \($0.1)" }.joined(separator: "\n") + "\n"
            return out
        }
        var end = lines.count
        for i in (start + 1)..<lines.count where lines[i].trimmingCharacters(in: .whitespaces).hasPrefix("[") {
            end = i; break
        }
        var result = lines
        var seen = Set<String>()
        for i in (start + 1)..<end {
            let trimmed = result[i].trimmingCharacters(in: .whitespaces)
            guard let eq = trimmed.firstIndex(of: "=") else { continue }
            let key = String(trimmed[..<eq].trimmingCharacters(in: .whitespaces))
            if let hit = wanted.first(where: { $0.0 == key }) {
                result[i] = "\(key) = \(hit.1)"
                seen.insert(key)
            }
        }
        let missing = wanted.filter { !seen.contains($0.0) }.map { "\($0.0) = \($0.1)" }
        result.insert(contentsOf: missing, at: end)
        return result.joined(separator: "\n")
    }

    static func defaultToml(hotkey: HotkeyConfig) -> String {
        """
        [engine]
        name = "qwen3_asr_mlx"

        [engines.qwen3_asr_mlx]
        model = "moona3k/mlx-qwen3-asr-1.7b-8bit"
        dtype = "float16"
        language = ""
        dflash2_model = ""
        dflash2_bits = 4
        dflash2_block_size = 8

        [interceptors]
        audio = []
        text = []

        [storage]
        save_recordings = true
        max_recordings_mb = 500
        max_recordings_count = 500

        [hotkey]
        key_code = \(hotkey.keyCode)
        key_name = "\(hotkey.keyName)"
        mode = "\(hotkey.mode)"
        """
    }
}
