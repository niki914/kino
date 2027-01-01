import AppKit

let app = NSApplication.shared
app.setActivationPolicy(.accessory) // menu-bar only, no Dock icon
let controller = AppController() // strong ref: NSApp.delegate is weak
app.delegate = controller
app.run()
