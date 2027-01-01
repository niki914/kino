import AppKit
import AVFoundation

/// Microphone + Accessibility status/request, following Hex's
/// `crates/capture/helper/Permissions.swift` mechanics (no Hex UI).
enum Permissions {
    static var microphoneStatus: AVAuthorizationStatus {
        AVCaptureDevice.authorizationStatus(for: .audio)
    }

    static var microphoneGranted: Bool { microphoneStatus == .authorized }

    static func requestMicrophone(_ completion: @escaping (Bool) -> Void = { _ in }) {
        AVCaptureDevice.requestAccess(for: .audio) { granted in
            DispatchQueue.main.async { completion(granted) }
        }
    }

    static var accessibilityTrusted: Bool { AXIsProcessTrusted() }

    /// Registers this binary in Accessibility and shows the system prompt.
    static func requestAccessibility() {
        let prompt = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        _ = AXIsProcessTrustedWithOptions([prompt: true] as CFDictionary)
    }

    static func openAccessibilitySettings() { openSettings(pane: "Privacy_Accessibility") }
    static func openMicrophoneSettings() { openSettings(pane: "Privacy_Microphone") }
    static func openInputMonitoringSettings() { openSettings(pane: "Privacy_ListenEvent") }

    // Same `x-apple.systempreferences:...?Privacy_*` URL form as Hex's permission_guide.m.
    private static func openSettings(pane: String) {
        if let url = URL(string: "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?\(pane)") {
            NSWorkspace.shared.open(url)
        }
    }
}
