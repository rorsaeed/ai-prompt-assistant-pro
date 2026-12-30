import { dirname, isAbsolute, join } from 'node:path'
import { dialog } from 'electron'
import type { BrowserWindow, OpenDialogOptions, OpenDialogReturnValue, SaveDialogOptions, SaveDialogReturnValue } from 'electron'
import { isExistingDirectory } from './save-folder'

/**
 * The app's open and save dialogs. Since Electron 43 a dialog given no folder opens in
 * Downloads, and Windows no longer brings back the folder the user last used. These two keep that:
 * the folder of the last file or folder chosen in any of the app's dialogs is remembered for the
 * session, and a dialog that names no folder of its own starts there. A dialog that names a folder
 * (the default save folder; a setting's current folder) keeps it. Nothing is stored.
 *
 * Each calls `dialog.showOpenDialog` / `dialog.showSaveDialog` when it runs, so an e2e test that
 * replaces them through `app.evaluate` still answers every dialog.
 */

let lastFolder: string | null = null

/** The folder a dialog that names none starts in, while it is still a folder on disk. */
function rememberedFolder(): string | null {
  return lastFolder !== null && isExistingDirectory(lastFolder) ? lastFolder : null
}

function remember(folder: string | undefined): void {
  if (folder !== undefined && folder.length > 0 && isAbsolute(folder)) lastFolder = folder
}

/** `options` with the remembered folder as its start, when it names none of its own. */
export function withRememberedFolder<T extends OpenDialogOptions | SaveDialogOptions>(options: T): T {
  const folder = rememberedFolder()
  if (folder === null) return options
  const current = options.defaultPath
  if (current === undefined || current.length === 0) return { ...options, defaultPath: folder }
  if (isAbsolute(current)) return options
  return { ...options, defaultPath: join(folder, current) }
}

export async function showOpenDialog(
  window: BrowserWindow | null | undefined,
  options: OpenDialogOptions
): Promise<OpenDialogReturnValue> {
  const shown = withRememberedFolder(options)
  const result = window ? await dialog.showOpenDialog(window, shown) : await dialog.showOpenDialog(shown)
  const first = result.filePaths[0]
  if (!result.canceled && first !== undefined) {
    remember(options.properties?.includes('openDirectory') === true ? first : dirname(first))
  }
  return result
}

export async function showSaveDialog(
  window: BrowserWindow | null | undefined,
  options: SaveDialogOptions
): Promise<SaveDialogReturnValue> {
  const shown = withRememberedFolder(options)
  const result = window ? await dialog.showSaveDialog(window, shown) : await dialog.showSaveDialog(shown)
  if (!result.canceled && result.filePath !== undefined && result.filePath.length > 0) remember(dirname(result.filePath))
  return result
}
