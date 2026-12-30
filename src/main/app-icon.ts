import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { app } from 'electron'

/**
 * The app's one icon, as a window wears it.
 *
 * `resources/app-icon.ico` is generated from the drawings in
 * `src/renderer/src/assets/` (`npm run icon:build`). electron-builder stamps it on
 * the executable and the installer, which is what a packaged window shows by default;
 * a window is still given it explicitly, so an unpackaged run and the taskbar show the
 * same icon rather than Electron's.
 */

const APP_ICON_FILE = 'app-icon.ico'

/**
 * Same resolution as `promptFillAssetDir` (prompt-fill.ts): beside the asar when
 * packaged, at the repository root in development. Null when the file is not there.
 */
export function appIconPath(): string | null {
  const resourcesRoot = process.resourcesPath
  if (typeof resourcesRoot === 'string' && resourcesRoot.length > 0) {
    const packaged = join(resourcesRoot, 'resources', APP_ICON_FILE)
    if (existsSync(packaged)) return packaged
  }
  const development = join(app.getAppPath(), 'resources', APP_ICON_FILE)
  return existsSync(development) ? development : null
}

/**
 * The `icon` option for a `BrowserWindow`. The file is an `.ico`, which only Windows
 * reads as a window icon, so every other platform keeps its default.
 */
export function windowIconOptions(): { icon?: string } {
  if (process.platform !== 'win32') return {}
  const icon = appIconPath()
  return icon === null ? {} : { icon }
}
