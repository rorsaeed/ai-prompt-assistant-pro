import { statSync } from 'node:fs'
import { isAbsolute, join } from 'node:path'

/**
 * The default save folder: `default_save_folder` is the folder every save dialog
 * starts in. A dialog keeps its suggested name; with a folder set, and still a folder on disk,
 * the name is placed in it. With no folder, or one that has gone (a removed drive, a deleted
 * folder), the dialog gets exactly the name, as it always did, and Windows picks the folder.
 */

/** True when `path` is an existing directory. A path that cannot be read is not one. */
export function isExistingDirectory(path: string): boolean {
  try {
    return statSync(path).isDirectory()
  } catch {
    return false
  }
}

/**
 * A save dialog's `defaultPath`. `suggestedName` is returned unchanged when no usable folder is
 * set, and also when it is already absolute: that caller chose the folder itself.
 */
export function saveDialogDefaultPath(
  suggestedName: string,
  folder: string | null | undefined,
  isDirectory: (path: string) => boolean = isExistingDirectory
): string {
  if (folder === null || folder === undefined || folder.length === 0) return suggestedName
  if (isAbsolute(suggestedName)) return suggestedName
  if (!isDirectory(folder)) return suggestedName
  return join(folder, suggestedName)
}

/**
 * The `defaultPath` of a dialog that picks a folder to save into (the storyboard's pages): the
 * default save folder when it is usable, otherwise nothing, as today.
 */
export function saveFolderDefaultPath(
  folder: string | null | undefined,
  isDirectory: (path: string) => boolean = isExistingDirectory
): string | undefined {
  if (folder === null || folder === undefined || folder.length === 0) return undefined
  return isDirectory(folder) ? folder : undefined
}
