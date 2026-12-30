import { randomUUID } from 'node:crypto'
import { existsSync } from 'node:fs'
import { copyFile, readFile, readdir, rm, unlink, utimes, writeFile } from 'node:fs/promises'
import { basename, extname, join } from 'node:path'
import { type BrowserWindow } from 'electron'

import type { Attachment } from '@shared/models'
import { isInside, tempFileFolders, type AppPaths } from './paths'
import { saveDialogDefaultPath } from './save-folder'
import { showOpenDialog, showSaveDialog } from './dialogs'

/**
 * Attachment and temp-file handling. `deleteUploadedFile`
 * is an unbounded delete primitive in the original, so every delete here is
 * path-validated against the two temp roots before it is reachable at all.
 *
 * also warns that Electron has no built-in "image"/"video"
 * file type, so the picker filters below restate the exact extension lists the
 * Flutter `FilePicker.platform.pickFiles(type: FileType.custom,...)` calls use.
 */

export const IMAGE_EXTENSIONS: readonly string[] = ['png', 'jpg', 'jpeg', 'webp']

export const VIDEO_EXTENSIONS: readonly string[] = [
  'mp4',
  'avi',
  'mov',
  'mkv',
  'webm',
  'flv',
  'wmv',
  'm4v'
]

export class FileService {
  /**
   * `saveFolder` reads `default_save_folder` at each save dialog: the folder the
   * dialogs start in, or `null` for today's name-only dialogs.
   */
  constructor(
    private readonly paths: AppPaths,
    private readonly saveFolder: () => string | null = () => null
  ) {}

  /** The save dialogs' `defaultPath`: the suggested name, in the default save folder if one is set. */
  private saveDefaultPath(suggestedName: string): string {
    return saveDialogDefaultPath(suggestedName, this.saveFolder())
  }

  async pickImages(window: BrowserWindow | null, multiple = true): Promise<Attachment[]> {
    return this.pick(window, 'Images', IMAGE_EXTENSIONS, multiple)
  }

  async pickVideos(window: BrowserWindow | null, multiple = true): Promise<Attachment[]> {
    return this.pick(window, 'Videos', VIDEO_EXTENSIONS, multiple)
  }

  /**
   * `FilePicker.platform.getDirectoryPath` —
   * the one caller in the app that needs a directory rather than a file.
   */
  async pickFolder(window: BrowserWindow | null): Promise<string | null> {
    const options: Electron.OpenDialogOptions = { properties: ['openDirectory'] }
    const result = await showOpenDialog(window, options)
    if (result.canceled) return null
    return result.filePaths[0] ?? null
  }

  private async pick(
    window: BrowserWindow | null,
    name: string,
    extensions: readonly string[],
    multiple: boolean
  ): Promise<Attachment[]> {
    const properties: ('openFile' | 'multiSelections')[] = multiple
      ? ['openFile', 'multiSelections']
      : ['openFile']
    const options = { properties, filters: [{ name, extensions: [...extensions] }] }
    const result = await showOpenDialog(window, options)
    if (result.canceled) return []
    return result.filePaths.map((path) => ({ path, name: basename(path) }))
  }

  /** `StorageService.saveUploadedFile`. */
  async storeImage(sourcePath: string, originalName: string): Promise<Attachment> {
    return this.store(sourcePath, originalName, this.paths.tempImagesDir)
  }

  /** `StorageService.saveUploadedVideo`. */
  async storeVideo(sourcePath: string, originalName: string): Promise<Attachment> {
    return this.store(sourcePath, originalName, this.paths.tempVideosDir)
  }

  private async store(
    sourcePath: string,
    originalName: string,
    destDir: string
  ): Promise<Attachment> {
    const filename = `${randomUUID()}_${originalName}`
    const destPath = join(destDir, filename)
    await copyFile(sourcePath, destPath)
    // copyFile keeps the source's modified time; the automatic temp clean-up ages a file from
    // when it arrived here, so the copy's clock starts now.
    const now = new Date()
    await utimes(destPath, now, now)
    return { path: destPath, name: originalName }
  }

  /**
   * `StorageService.deleteUploadedFile`, narrowed
   * to the two temp roots. Anything outside them is refused rather than deleted.
   */
  async deleteUploaded(filePath: string): Promise<void> {
    if (!this.isTempFile(filePath)) {
      throw new Error('Refusing to delete a file outside the temp attachment folders')
    }
    if (existsSync(filePath)) await unlink(filePath)
  }

  private isTempFile(filePath: string): boolean {
    return (
      isInside(this.paths.tempImagesDir, filePath) ||
      isInside(this.paths.tempVideosDir, filePath)
    )
  }

  /**
   * Reads an attachment back as a `data:` URL. The renderer has no filesystem
   * access, and a `file://` src is blocked by the CSP, so previews come across
   * the bridge as bytes. Restricted to the temp roots for the same reason as
   * the delete primitive.
   */
  async readAsDataUrl(filePath: string): Promise<string | null> {
    if (!this.isTempFile(filePath)) return null
    if (!existsSync(filePath)) return null
    const bytes = await readFile(filePath)
    const mime = mimeForExtension(extname(filePath).toLowerCase())
    return `data:${mime};base64,${bytes.toString('base64')}`
  }

  /**
   * A preview for a reference image the user picked or dropped.
   *
   * Image Studio's `_pickMedia` keeps
   * the *original* path rather than copying the file the way Chat's uploads do,
   * and the DB row stores that path — so a reference thumbnail necessarily
   * points outside the temp roots and `readAsDataUrl` would refuse it.
   *
   * The extension check is what bounds this: it reads image bytes only. It is
   * not a new capability class — `files.storeImage` already copies an arbitrary
   * source path into a readable root — but it is the narrower of the two, so it
   * is what the reference previews use.
   */
  async readImageAsDataUrl(filePath: string): Promise<string | null> {
    const ext = extname(filePath).toLowerCase()
    if (!IMAGE_EXTENSIONS.includes(ext.replace('.', ''))) return null
    if (!existsSync(filePath)) return null
    const bytes = await readFile(filePath)
    return `data:${mimeForExtension(ext)};base64,${bytes.toString('base64')}`
  }

  /**
   * `StorageService.deleteTempFiles`.
   */
  async deleteTempFiles(): Promise<number> {
    let count = 0
    for (const dir of tempFileFolders(this.paths)) {
      if (!existsSync(dir)) continue
      for (const entry of await readdir(dir, { withFileTypes: true })) {
        if (entry.isFile()) {
          await rm(join(dir, entry.name))
          count += 1
        }
      }
    }
    return count
  }

  /**
   * Writes an exported conversation to a user-picked destination. Replaces the
   * original's `share_plus` call, which has no Electron equivalent — recorded as
   * save dialog.
   */
  async saveExport(
    window: BrowserWindow | null,
    suggestedName: string,
    contents: string,
    extension: 'txt' | 'json' | 'md'
  ): Promise<string | null> {
    const options = {
      defaultPath: this.saveDefaultPath(suggestedName),
      // Markdown is named as such; the other two keep their original filter names.
      filters: [{ name: extension === 'md' ? 'Markdown' : extension.toUpperCase(), extensions: [extension] }]
    }
    const result = await showSaveDialog(window, options)
    if (result.canceled || result.filePath === undefined) return null
    await writeFile(result.filePath, contents, 'utf8')
    return result.filePath
  }
}

const MIME_BY_EXT: Record<string, string> = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.bmp': 'image/bmp',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.mov': 'video/quicktime',
  '.mkv': 'video/x-matroska',
  '.m4v': 'video/x-m4v',
  '.avi': 'video/x-msvideo',
  '.wmv': 'video/x-ms-wmv',
  '.flv': 'video/x-flv',
  '.wav': 'audio/wav',
  '.mp3': 'audio/mpeg',
  '.flac': 'audio/flac',
  '.ogg': 'audio/ogg',
  '.opus': 'audio/ogg',
  '.m4a': 'audio/mp4',
  '.aac': 'audio/aac'
}

function mimeForExtension(ext: string): string {
  return MIME_BY_EXT[ext] ?? 'application/octet-stream'
}
