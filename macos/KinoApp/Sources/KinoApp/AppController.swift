import AppKit
import AVFoundation
import Foundation

final class AppController: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private enum State { case idle, recording, transcribing }

    private var statusItem: NSStatusItem!
    private var monitor: HotkeyMonitor!
    private let config = ConfigStore()
    private var hotkey: HotkeyConfig
    private let recorder = AudioRecorder()
    private var state: State = .idle
    private var daemonOnline = false
    private var pingGeneration = 0
    private var lastMessage = ""
    private var recordStart: Date?
    private var capturing = false
    private var timer: Timer?

    override init() {
        hotkey = config.loadHotkey()
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        monitor = HotkeyMonitor(hotkey: hotkey)
        monitor.onPress = { [weak self] in self?.startRecording() }
        monitor.onRelease = { [weak self] in self?.stopRecording() }
        monitor.onCapture = { [weak self] code in self?.handleCapture(code) }

        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        item.menu = NSMenu()
        item.menu?.delegate = self
        statusItem = item

        _ = monitor.start() // false until Accessibility/Input Monitoring granted; retried below
        refreshDaemon()
        refreshIcon()
        timer = Timer.scheduledTimer(withTimeInterval: 3, repeats: true) { [weak self] _ in
            guard let self, let monitor else { return }
            if !monitor.isRunning { _ = monitor.start() }
            refreshIcon()
        }
    }

    // MARK: - Menu

    func menuWillOpen(_ menu: NSMenu) {
        rebuild(menu)
        refreshDaemon()
    }

    private func rebuild(_ menu: NSMenu) {
        menu.removeAllItems()
        func add(_ title: String, action: Selector? = nil, enabled: Bool = true) {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: "")
            if action != nil { item.target = self }
            item.isEnabled = enabled
            menu.addItem(item)
        }

        add("Status: \(displayStatus)", enabled: false)
        add("Hotkey: \(hotkey.keyName) (\(hotkey.keyCode)) · \(hotkey.mode)", enabled: false)
        add(capturing ? "Press any key… (Esc cancels; click to cancel)" : "Change Hotkey…",
            action: #selector(changeHotkey))
        menu.addItem(.separator())

        let mic = Permissions.microphoneStatus
        add("Microphone: \(permissionLabel(mic))", enabled: false)
        if !Permissions.microphoneGranted {
            add("Request Microphone", action: #selector(requestMicrophone))
            add("Open Microphone Settings", action: #selector(openMicrophoneSettings))
        }

        add("Accessibility: \(Permissions.accessibilityTrusted ? "Granted" : "Not trusted")", enabled: false)
        if !Permissions.accessibilityTrusted {
            add("Request Accessibility", action: #selector(requestAccessibility))
            add("Open Accessibility Settings", action: #selector(openAccessibilitySettings))
        }

        if let monitor, !monitor.isRunning {
            add("Hotkey monitor inactive — grant Accessibility or Input Monitoring", enabled: false)
            add("Open Input Monitoring Settings", action: #selector(openInputMonitoringSettings))
        }

        menu.addItem(.separator())
        add("Daemon: \(daemonOnline ? "online" : "offline") (\(UDSClient().socketPath))", enabled: false)
        add("Check Daemon", action: #selector(checkDaemon))
        if !lastMessage.isEmpty { add(lastMessage, enabled: false) }
        menu.addItem(.separator())
        add("Quit KinoApp", action: #selector(quitApp))
    }

    private func permissionLabel(_ status: AVAuthorizationStatus) -> String {
        switch status {
        case .authorized: return "Granted"
        case .denied: return "Denied"
        case .restricted: return "Restricted"
        default: return "Not requested"
        }
    }

    private var displayStatus: String {
        if capturing { return "Capturing hotkey…" }
        switch state {
        case .recording: return "Recording…"
        case .transcribing: return "Transcribing…"
        case .idle: return daemonOnline ? "Idle" : "Daemon Offline"
        }
    }

    private func refreshIcon() {
        guard let button = statusItem?.button else { return }
        let symbol: String
        if capturing { symbol = "keyboard" }
        else {
            switch state {
            case .recording: symbol = "mic.fill"
            case .transcribing: symbol = "waveform"
            case .idle: symbol = daemonOnline ? "mic" : "mic.slash"
            }
        }
        let image = NSImage(systemSymbolName: symbol, accessibilityDescription: displayStatus)
        image?.isTemplate = true
        button.image = image
        button.toolTip = "KinoApp — \(displayStatus)"
    }

    // MARK: - Actions

    @objc private func changeHotkey() {
        if capturing {
            monitor.cancelCapture()
            capturing = false
            lastMessage = ""
        } else {
            capturing = true
            monitor.beginCapture()
            lastMessage = "Press any key to bind… (Esc cancels)"
        }
        refreshIcon()
    }

    @objc private func requestMicrophone() {
        Permissions.requestMicrophone { [weak self] granted in
            self?.lastMessage = granted ? "" : "Microphone denied — enable it in Settings"
            self?.refreshIcon()
        }
    }

    @objc private func requestAccessibility() {
        Permissions.requestAccessibility()
        lastMessage = "Approve KinoApp in Accessibility, then reopen this menu"
        refreshIcon()
    }

    @objc private func openAccessibilitySettings() { Permissions.openAccessibilitySettings() }
    @objc private func openMicrophoneSettings() { Permissions.openMicrophoneSettings() }
    @objc private func openInputMonitoringSettings() { Permissions.openInputMonitoringSettings() }

    @objc private func checkDaemon() { refreshDaemon() }

    @objc private func quitApp() { NSApp.terminate(nil) }

    private func handleCapture(_ code: Int?) {
        capturing = false
        guard let code else { refreshIcon(); return }
        hotkey = HotkeyConfig(keyCode: code)
        monitor.setHotkey(hotkey)
        do {
            try config.saveHotkey(hotkey)
            lastMessage = "Hotkey set to \(hotkey.keyName) (\(code))"
        } catch {
            lastMessage = "Failed to save hotkey: \(error.localizedDescription)"
        }
        refreshIcon()
    }

    // MARK: - Recording flow

    private func startRecording() {
        guard state == .idle, !capturing else { return }
        guard Permissions.microphoneGranted else {
            lastMessage = "Microphone permission needed"
            Permissions.requestMicrophone { [weak self] granted in
                self?.lastMessage = granted ? "" : "Microphone denied — enable it in Settings"
                self?.refreshIcon()
            }
            refreshIcon()
            return
        }
        do {
            try recorder.start()
            state = .recording
            recordStart = Date()
            lastMessage = ""
        } catch {
            lastMessage = "Recording failed: \(error.localizedDescription)"
        }
        refreshIcon()
    }

    private func stopRecording() {
        guard state == .recording else { return }
        state = .idle
        recordStart = nil
        guard let (url, duration) = try? recorder.stop() else { refreshIcon(); return }
        // ponytail: 150 ms floor discards accidental taps; duration of written samples is authoritative.
        guard duration >= 0.15 else {
            try? FileManager.default.removeItem(at: url)
            refreshIcon()
            return
        }
        state = .transcribing
        refreshIcon()
        let client = UDSClient()
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            defer { try? FileManager.default.removeItem(at: url) }
            do {
                let response = try client.transcribe(audioPath: url.path)
                let text = response.text ?? ""
                DispatchQueue.main.async { [weak self] in
                    guard let self else { return }
                    self.daemonOnline = true
                    self.state = .idle
                    if text.isEmpty {
                        self.lastMessage = "Empty transcript"
                    } else if Clipboard.paste(text: text) {
                        self.lastMessage = "Pasted: \(text.prefix(80))"
                    } else {
                        self.lastMessage = "Copied: \(text.prefix(80)) — grant Accessibility to auto-paste"
                    }
                    self.refreshIcon()
                }
            } catch {
                DispatchQueue.main.async { [weak self] in
                    guard let self else { return }
                    self.state = .idle
                    if case UDSClientError.offline = error { self.daemonOnline = false }
                    self.lastMessage = error.localizedDescription
                    self.refreshIcon()
                }
            }
        }
    }

    private func refreshDaemon() {
        guard state != .transcribing else { return }
        pingGeneration += 1
        let generation = pingGeneration
        let client = UDSClient()
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let online = (try? client.ping())?.ok == true
            DispatchQueue.main.async {
                guard let self, self.pingGeneration == generation else { return }
                self.daemonOnline = online
                self.refreshIcon()
            }
        }
    }
}
