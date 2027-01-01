import Darwin
import Foundation

struct PingResponse: Decodable {
    let ok: Bool
    let version: String?
    let engine: String?
    let loaded: Bool?
    let pid: Int?
}

struct TranscribeResponse: Decodable {
    let ok: Bool
    let text: String?
    let language: String?
    let error: String?
}

enum UDSClientError: Error, LocalizedError {
    case offline(String)
    case server(String)
    case badResponse(String)
    var errorDescription: String? {
        switch self {
        case .offline(let message): return "daemon offline: \(message)"
        case .server(let message): return "daemon error: \(message)"
        case .badResponse(let message): return "bad daemon response: \(message)"
        }
    }
}

/// Newline-delimited JSON over `AF_UNIX`/`SOCK_STREAM` per SPEC.md §3:
/// one request line, one response line, then the daemon closes.
struct UDSClient {
    let socketPath: String

    init(home: URL = ConfigStore.kinoHome) {
        socketPath = home.appendingPathComponent("run/kino.sock").path
    }

    /// Exact wire framing: sorted-key JSON + trailing `\n`.
    static func frame(_ object: [String: Any]) throws -> Data {
        var data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        data.append(0x0A)
        return data
    }

    func ping() throws -> PingResponse {
        try request(["op": "ping"], timeoutSeconds: 10)
    }

    func transcribe(audioPath: String, saveRecording: Bool? = nil) throws -> TranscribeResponse {
        var object: [String: Any] = [
            "op": "transcribe",
            "audio_path": audioPath,
            "language": NSNull(),
            "hotwords": [String](),
            "prompt": NSNull(),
        ]
        if let saveRecording { object["save_recording"] = saveRecording }
        let response: TranscribeResponse = try request(object, timeoutSeconds: 300)
        if !response.ok { throw UDSClientError.server(response.error ?? "unknown error") }
        return response
    }

    private func request<T: Decodable>(_ object: [String: Any], timeoutSeconds: Int) throws -> T {
        let data = try roundTrip(Self.frame(object), timeoutSeconds: timeoutSeconds)
        do { return try JSONDecoder().decode(T.self, from: data) }
        catch { throw UDSClientError.badResponse("\(error)") }
    }

    private func roundTrip(_ payload: Data, timeoutSeconds: Int) throws -> Data {
        guard socketPath.utf8.count < 104 else {
            throw UDSClientError.offline("socket path too long: \(socketPath)")
        }
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw UDSClientError.offline(String(cString: strerror(errno))) }
        defer { close(fd) }
        var noSigPipe: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))

        var timeout = timeval(tv_sec: timeoutSeconds, tv_usec: 0)
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))

        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let pathBytes = Array(socketPath.utf8CString)
        withUnsafeMutablePointer(to: &address.sun_path) { pointer in
            pointer.withMemoryRebound(to: UInt8.self, capacity: pathBytes.count) { bytes in
                bytes.update(from: pathBytes.map(UInt8.init(bitPattern:)), count: pathBytes.count)
            }
        }
        let connected = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard connected == 0 else {
            throw UDSClientError.offline("\(socketPath): \(String(cString: strerror(errno)))")
        }

        try payload.withUnsafeBytes { raw in
            var sent = 0
            while sent < payload.count {
                let written = send(fd, raw.baseAddress!.advanced(by: sent), payload.count - sent, 0)
                guard written > 0 else {
                    throw UDSClientError.offline(String(cString: strerror(errno)))
                }
                sent += written
            }
        }

        var response = Data()
        var chunk = [UInt8](repeating: 0, count: 4096)
        while true {
            let count = recv(fd, &chunk, chunk.count, 0)
            guard count > 0 else {
                if response.isEmpty { throw UDSClientError.offline(String(cString: strerror(errno))) }
                break
            }
            response.append(contentsOf: chunk[..<count])
            if chunk[..<count].contains(0x0A) { break }
        }
        return response
    }
}
