import AVFoundation
import Foundation

enum AudioRecorderError: Error, LocalizedError {
    case noInputDevice
    case converterUnavailable
    var errorDescription: String? {
        switch self {
        case .noInputDevice: return "no microphone input available"
        case .converterUnavailable: return "audio format conversion unavailable"
        }
    }
}

/// Records via `AVAudioEngine`, converts in the tap to 16 kHz mono Int16,
/// and writes a WAV file on stop.
/// ponytail: samples held in memory (short push-to-talk clips; stream to
/// disk only if clip length becomes a problem).
final class AudioRecorder {
    private var engine: AVAudioEngine?
    private let lock = NSLock()
    private var samples: [Int16] = []
    private(set) var isRecording = false

    func start() throws {
        let engine = AVAudioEngine()
        let input = engine.inputNode
        let format = input.inputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw AudioRecorderError.noInputDevice
        }
        guard let target = AVAudioFormat(
            commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 1, interleaved: true),
            let converter = AVAudioConverter(from: format, to: target)
        else { throw AudioRecorderError.converterUnavailable }

        lock.lock(); samples = []; lock.unlock()
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, _ in
            guard let self else { return }
            let capacity = AVAudioFrameCount(Double(buffer.frameCapacity) * 16_000 / format.sampleRate) + 16
            guard let out = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else { return }
            var consumed = false
            var outError: NSError?
            converter.convert(to: out, error: &outError) { _, status in
                if consumed { status.pointee = .noDataNow; return nil }
                consumed = true
                status.pointee = .haveData
                return buffer
            }
            if out.frameLength > 0, let channel = out.int16ChannelData {
                lock.lock()
                samples.append(contentsOf: UnsafeBufferPointer(start: channel[0], count: Int(out.frameLength)))
                lock.unlock()
            }
        }
        engine.prepare()
        try engine.start()
        self.engine = engine
        isRecording = true
    }

    func stop() throws -> (url: URL, duration: Double) {
        guard let engine else { throw AudioRecorderError.noInputDevice }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        self.engine = nil
        isRecording = false
        lock.lock(); let copy = samples; lock.unlock()
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("kino-\(UUID().uuidString).wav")
        try Self.wavData(samples: copy).write(to: url)
        return (url, Double(copy.count) / 16_000)
    }

    static func wavData(samples: [Int16], sampleRate: Int32 = 16_000) -> Data {
        var data = Data()
        func u32(_ value: UInt32) { var v = value.littleEndian; withUnsafeBytes(of: &v) { data.append(contentsOf: $0) } }
        func u16(_ value: UInt16) { var v = value.littleEndian; withUnsafeBytes(of: &v) { data.append(contentsOf: $0) } }
        data.append(contentsOf: "RIFF".utf8)
        u32(UInt32(36 + samples.count * 2))
        data.append(contentsOf: "WAVE".utf8)
        data.append(contentsOf: "fmt ".utf8)
        u32(16); u16(1); u16(1) // PCM, mono
        u32(UInt32(sampleRate)); u32(UInt32(sampleRate * 2)); u16(2); u16(16)
        data.append(contentsOf: "data".utf8)
        u32(UInt32(samples.count * 2))
        for sample in samples { u16(UInt16(bitPattern: sample)) }
        return data
    }
}
