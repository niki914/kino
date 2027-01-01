import AppKit
import CoreGraphics

/// Paste `text` at the cursor while restoring the user's previous
/// clipboard contents ~150 ms later.
enum Clipboard {
    /// Returns false when untrusted: transcript stays on the pasteboard
    /// (no synthetic Cmd+V, no restore that would clear it).
    @discardableResult
    static func paste(text: String) -> Bool {
        let trusted = AXIsProcessTrusted()
        let pasteboard = NSPasteboard.general
        let saved: [[NSPasteboard.PasteboardType: Data]] = (pasteboard.pasteboardItems ?? []).map { item in
            var copy: [NSPasteboard.PasteboardType: Data] = [:]
            for type in item.types {
                if let data = item.data(forType: type) { copy[type] = data }
            }
            return copy
        }
        pasteboard.clearContents()
        _ = pasteboard.setString(text, forType: .string)
        guard trusted else { return false }
        sendCommandV()
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
            let pasteboard = NSPasteboard.general
            pasteboard.clearContents()
            guard !saved.isEmpty else { return }
            let items = saved.map { dict -> NSPasteboardItem in
                let item = NSPasteboardItem()
                for (type, data) in dict { item.setData(data, forType: type) }
                return item
            }
            pasteboard.writeObjects(items)
        }
        return true
    }

    private static func sendCommandV() {
        let source = CGEventSource(stateID: .combinedSessionState)
        let down = CGEvent(keyboardEventSource: source, virtualKey: 9, keyDown: true) // 9 = ⌘V's V
        down?.flags = [.maskCommand]
        down?.post(tap: .cgSessionEventTap)
        let up = CGEvent(keyboardEventSource: source, virtualKey: 9, keyDown: false)
        up?.flags = [.maskCommand]
        up?.post(tap: .cgSessionEventTap)
    }
}
