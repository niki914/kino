import Darwin
import XCTest
@testable import KinoApp

final class KinoAppTests: XCTestCase {
    private func tempConfigURL() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("kino-test-\(UUID().uuidString)", isDirectory: true)
            .appendingPathComponent("config.toml")
    }

    func testParseDefaultSpecConfig() {
        let toml = ConfigStore.defaultToml(hotkey: .defaultHotkey)
        XCTAssertEqual(ConfigStore.parseHotkey(toml), HotkeyConfig(keyCode: 61, keyName: "right_option", mode: "hold"))
    }

    func testMissingFileGivesDefault() {
        XCTAssertEqual(ConfigStore(fileURL: tempConfigURL()).loadHotkey(), .defaultHotkey)
    }

    func testUpdatePreservesOtherSections() throws {
        let url = tempConfigURL()
        let store = ConfigStore(fileURL: url)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let sample = """
        [engine]
        name = "qwen3_asr_mlx"

        [engines.qwen3_asr_mlx]
        model = "moona3k/mlx-qwen3-asr-1.7b-4bit"

        [hotkey]
        key_code = 61
        key_name = "right_option"
        mode = "hold"

        [storage]
        max_recordings_mb = 500
        """
        try sample.write(to: url, atomically: true, encoding: .utf8)
        try store.saveHotkey(HotkeyConfig(keyCode: 58, keyName: "left_option", mode: "hold"))

        let updated = try String(contentsOf: url, encoding: .utf8)
        XCTAssertTrue(updated.contains(#"model = "moona3k/mlx-qwen3-asr-1.7b-4bit""#))
        XCTAssertTrue(updated.contains("max_recordings_mb = 500"))
        XCTAssertTrue(updated.contains("key_code = 58"))
        XCTAssertTrue(updated.contains(#"key_name = "left_option""#))
        XCTAssertFalse(updated.contains("key_code = 61"))
        XCTAssertEqual(store.loadHotkey(), HotkeyConfig(keyCode: 58, keyName: "left_option", mode: "hold"))
    }

    func testUpdateAppendsMissingHotkeySection() {
        let updated = ConfigStore.updatedToml("[engine]\nname = \"qwen3_asr_mlx\"\n",
                                              hotkey: HotkeyConfig(keyCode: 49))
        XCTAssertTrue(updated.contains("[engine]"))
        XCTAssertEqual(ConfigStore.parseHotkey(updated).keyCode, 49)
        XCTAssertEqual(ConfigStore.parseHotkey(updated).keyName, "space")
    }

    func testKeyNameDerivation() {
        XCTAssertEqual(HotkeyConfig(keyCode: 61).keyName, "right_option")
        XCTAssertEqual(HotkeyConfig(keyCode: 58).keyName, "left_option")
        XCTAssertEqual(HotkeyConfig(keyCode: 999).keyName, "key_999")
    }

    func testPingFrame() throws {
        let data = try UDSClient.frame(["op": "ping"])
        XCTAssertEqual(String(data: data, encoding: .utf8), "{\"op\":\"ping\"}\n")
    }

    func testTranscribeFrameFields() throws {
        let object: [String: Any] = [
            "op": "transcribe", "audio_path": "/tmp/clip.wav",
            "language": NSNull(), "hotwords": [String](), "prompt": NSNull(),
            "save_recording": true,
        ]
        let text = String(data: try UDSClient.frame(object), encoding: .utf8)!
        XCTAssertTrue(text.hasSuffix("\n"))
        let parsed = try JSONSerialization.jsonObject(with: Data(text.dropLast().utf8)) as! [String: Any]
        XCTAssertEqual(parsed["op"] as? String, "transcribe")
        XCTAssertEqual(parsed["audio_path"] as? String, "/tmp/clip.wav")
        XCTAssertEqual(parsed["save_recording"] as? Bool, true)
        XCTAssertEqual((parsed["hotwords"] as? [Any])?.count, 0)
        XCTAssertTrue(parsed["language"] is NSNull)
    }

    func testPingRoundTripAgainstFakeDaemon() throws {
        // /tmp, not NSTemporaryDirectory(): the full sock path must fit sun_path (104 bytes).
        let home = URL(fileURLWithPath: "/tmp")
            .appendingPathComponent("kino-test-\(UUID().uuidString)", isDirectory: true)
        let runDir = home.appendingPathComponent("run", isDirectory: true)
        try FileManager.default.createDirectory(at: runDir, withIntermediateDirectories: true)
        let path = runDir.appendingPathComponent("kino.sock").path

        let listening = DispatchSemaphore(value: 0)
        let done = DispatchSemaphore(value: 0)
        let server = Thread {
            defer { done.signal() }
            let fd = socket(AF_UNIX, SOCK_STREAM, 0)
            var address = sockaddr_un()
            address.sun_family = sa_family_t(AF_UNIX)
            let bytes = Array(path.utf8CString)
            withUnsafeMutablePointer(to: &address.sun_path) { pointer in
                pointer.withMemoryRebound(to: UInt8.self, capacity: bytes.count) { target in
                    target.update(from: bytes.map(UInt8.init(bitPattern:)), count: bytes.count)
                }
            }
            let bound = withUnsafePointer(to: &address) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
                }
            }
            guard bound == 0, listen(fd, 1) == 0 else { listening.signal(); return }
            listening.signal()
            let client = accept(fd, nil, nil)
            guard client >= 0 else { return }
            defer { close(client); close(fd) }
            var request = Data()
            var chunk = [UInt8](repeating: 0, count: 256)
            while !request.contains(0x0A) {
                let count = recv(client, &chunk, chunk.count, 0)
                guard count > 0 else { return }
                request.append(contentsOf: chunk[..<count])
            }
            XCTAssertEqual(String(data: request, encoding: .utf8), "{\"op\":\"ping\"}\n")
            let response = "{\"ok\":true,\"version\":\"0.1.0\",\"engine\":\"qwen3_asr_mlx\",\"loaded\":true,\"pid\":4242}\n"
            _ = response.withCString { send(client, $0, strlen($0), 0) }
        }
        server.start()
        listening.wait()
        let ping = try UDSClient(home: home).ping()
        XCTAssertTrue(ping.ok)
        XCTAssertEqual(ping.pid, 4242)
        XCTAssertEqual(ping.engine, "qwen3_asr_mlx")
        done.wait(timeout: .now() + 5)
    }

    func testWAVHeader() {
        let data = AudioRecorder.wavData(samples: [0, 1000, -1000])
        XCTAssertEqual(data.count, 44 + 6)
        XCTAssertEqual(String(data: data[0..<4], encoding: .utf8), "RIFF")
        XCTAssertEqual(String(data: data[8..<12], encoding: .utf8), "WAVE")
        XCTAssertEqual([UInt8](data[22..<24]), [1, 0]) // mono
        XCTAssertEqual([UInt8](data[24..<28]), [0x80, 0x3E, 0, 0]) // 16000 Hz LE
        XCTAssertEqual([UInt8](data[44..<46]), [0x00, 0x00])
        XCTAssertEqual([UInt8](data[46..<48]), [0xE8, 0x03]) // 1000 LE
    }
}
