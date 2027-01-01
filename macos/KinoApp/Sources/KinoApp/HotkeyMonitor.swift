import AppKit
import CoreGraphics

/// Global listen-only `CGEvent` tap: `.flagsChanged` for modifiers (left vs
/// right distinguished by keycode, e.g. 58 vs 61), `.keyDown`/`.keyUp` for
/// regular keys. Also serves one-shot rebinding capture.
final class HotkeyMonitor {
    private(set) var hotkey: HotkeyConfig
    var onPress: (() -> Void)?
    var onRelease: (() -> Void)?
    var onCapture: ((Int?) -> Void)? // nil = cancelled (Esc)
    private(set) var capturing = false

    private var tap: CFMachPort?
    private var source: CFRunLoopSource?
    private var isDown = false

    init(hotkey: HotkeyConfig) { self.hotkey = hotkey }

    var isRunning: Bool { tap != nil }

    private func releaseIfDown() {
        if isDown { isDown = false; onRelease?() }
    }

    func setHotkey(_ hotkey: HotkeyConfig) {
        self.hotkey = hotkey
        releaseIfDown()
    }

    func beginCapture() { capturing = true }
    func cancelCapture() { capturing = false }

    /// Returns false when macOS refuses the tap (no Accessibility / Input
    /// Monitoring yet). Cheap to retry later; tap-disabled events re-enable.
    @discardableResult
    func start() -> Bool {
        if tap != nil { return true }
        var mask: CGEventMask = 0
        for type: CGEventType in [.flagsChanged, .keyDown, .keyUp, .tapDisabledByUserInput, .tapDisabledByTimeout] {
            mask |= CGEventMask(1) << UInt64(type.rawValue)
        }
        let refcon = Unmanaged.passUnretained(self).toOpaque()
        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap, place: .headInsertEventTap, options: .listenOnly,
            eventsOfInterest: mask,
            callback: { _, type, event, refcon in
                guard let refcon else { return Unmanaged.passUnretained(event) }
                Unmanaged<HotkeyMonitor>.fromOpaque(refcon).takeUnretainedValue()
                    .handle(type: type, event: event)
                return Unmanaged.passUnretained(event)
            },
            userInfo: refcon)
        else { return false }
        self.tap = tap
        let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        self.source = source
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
        return true
    }

    func handle(type: CGEventType, event: CGEvent) {
        if type == .tapDisabledByUserInput || type == .tapDisabledByTimeout {
            releaseIfDown()
            if let tap { CGEvent.tapEnable(tap: tap, enable: true) }
            return
        }
        let code = Int(event.getIntegerValueField(.keyboardEventKeycode))

        if capturing {
            guard type == .keyDown || type == .flagsChanged else { return }
            if code == 57 { return } // Caps Lock excluded from capture
            capturing = false
            onCapture?(code == 53 ? nil : code) // 53 = Escape cancels
            return
        }

        guard code == hotkey.keyCode else { return }
        if HotkeyKeys.modifierKeyCodes.contains(code) {
            guard type == .flagsChanged else { return }
            let down = event.flags.contains(HotkeyKeys.flag(for: code))
            if down && !isDown { isDown = true; onPress?() }
            else if !down && isDown { isDown = false; onRelease?() }
        } else if type == .keyDown {
            if event.getIntegerValueField(.keyboardEventAutorepeat) != 0 { return }
            if !isDown { isDown = true; onPress?() }
        } else if type == .keyUp, isDown {
            isDown = false; onRelease?()
        }
    }
}

enum HotkeyKeys {
    static let modifierKeyCodes: Set<Int> = [54, 55, 56, 58, 59, 60, 61, 62, 63]

    static func flag(for code: Int) -> CGEventFlags {
        switch code {
        case 54, 55: return .maskCommand
        case 56, 60: return .maskShift
        case 59, 62: return .maskControl
        case 63: return .maskSecondaryFn
        default: return .maskAlternate // 58 left_option, 61 right_option
        }
    }

    static func name(for code: Int) -> String {
        names[code] ?? "key_\(code)"
    }

    private static let names: [Int: String] = [
        54: "right_command", 55: "left_command", 56: "left_shift", 57: "caps_lock",
        58: "left_option", 59: "left_control", 60: "right_shift", 61: "right_option",
        62: "right_control", 63: "function",
        0: "a", 1: "s", 2: "d", 3: "f", 4: "h", 5: "g", 6: "z", 7: "x", 8: "c", 9: "v",
        11: "b", 12: "q", 13: "w", 14: "e", 15: "r", 16: "y", 17: "t",
        18: "1", 19: "2", 20: "3", 21: "4", 22: "6", 23: "5", 24: "=", 25: "9", 26: "7",
        27: "-", 28: "8", 29: "0", 30: "]", 31: "o", 32: "u", 33: "[", 34: "i", 35: "p",
        37: "l", 38: "j", 39: "'", 40: "k", 41: ";", 42: "\\", 43: ",", 44: "/", 45: "n",
        46: "m", 47: ".", 49: "space", 50: "`", 51: "delete", 53: "escape",
        36: "return", 48: "tab", 122: "f1", 120: "f2", 99: "f3", 118: "f4", 96: "f5",
        97: "f6", 98: "f7", 100: "f8", 101: "f9", 111: "f10", 103: "f11", 109: "f12",
    ]
}
