//. A bare Electron main that shows tests/e2e/design/fixture.html, so the
// design audit's measuring helpers can be proven against known faults without the app.
import { app, BrowserWindow, screen } from 'electron'
import { env } from 'node:process'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

// Keep Chromium's profile out of the user's real application-data folder. The spec creates
// the folder and removes it once the app has closed.
const userData = env.APA_DESIGN_FIXTURE_USER_DATA
if (!userData) throw new Error('APA_DESIGN_FIXTURE_USER_DATA must name the fixture profile folder')
app.setPath('userData', userData)

// APA_BACKGROUND_WINDOW (playwright.config.ts sets it): parked beyond the left edge of every
// display and never activated, as the app's own windows are (src/main/background-window.ts).
// Frameless then, like the app's window on Windows: a framed window that has never been
// activated reports its frame insets differently, and setContentSize misses by the border.
// With no resize border either: on Electron 45 a frameless window off every display that
// keeps one grows by the border's 16 x 8 px whenever it is resized.
const parked = env.APA_BACKGROUND_WINDOW === '1'

void app.whenReady().then(async () => {
  const leftmost = Math.min(0, ...screen.getAllDisplays().map((d) => d.bounds.x))
  const win = new BrowserWindow({
    width: 900,
    height: 700,
    useContentSize: true,
    ...(parked ? { x: leftmost - 900 - 4000, y: 0, frame: false, thickFrame: false, focusable: false, show: false } : {}),
    webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true }
  })
  await win.loadFile(join(dirname(fileURLToPath(import.meta.url)), 'fixture.html'))
  if (parked) win.showInactive()
})

app.on('window-all-closed', () => app.quit())
