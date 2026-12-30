import type { Dirent } from 'node:fs'
import { readFile, readdir, writeFile } from 'node:fs/promises'
import { extname, join } from 'node:path'
import { BULK_ANALYSIS_IMAGE_EXTENSIONS } from '@shared/ipc'

/**
 * Bulk Analysis's filesystem work: the recursive image scan
 * (`StorageService.getImageFiles`), the sibling
 * `.txt` writer (`savePromptToTextFile`, `:639-643`), and a thumbnail reader for
 * the results grid. Free functions rather than a class — unlike `FileService`,
 * nothing here holds state or an `AppPaths` root; the folder is wherever the
 * user pointed the picker.
 */

const THUMBNAIL_MIME_BY_EXT: Readonly<Record<string, string>> = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.bmp': 'image/bmp',
  '.tif': 'image/tiff',
  '.tiff': 'image/tiff'
}

/** How many files are scanned between a progress push and an event-loop yield. */
const PROGRESS_CHUNK = 200

/**
 * `getImageFiles`: a recursive,
 * `followLinks: false` walk, filtered to the eight image extensions and sorted
 * case-insensitively.
 *
 * `onProgress` fires — and control is yielded back to the event loop — every
 * `PROGRESS_CHUNK` files. A real photo library can hold tens of thousands of
 * entries; one uninterrupted synchronous walk would starve every other IPC
 * handler (and the renderer awaiting them) until it finished. This is what
 * keeps a large folder from freezing the app, the one place the original's
 * design does not survive contact with a real library.
 */
export async function detectImages(
  folderPath: string,
  onProgress?: (scanned: number) => void
): Promise<string[]> {
  const images: string[] = []
  const state = { scanned: 0 }
  await walk(folderPath, images, state, onProgress)
  onProgress?.(state.scanned)
  return images.sort(compareImagePathsOrdinal)
}

async function walk(
  dir: string,
  images: string[],
  state: { scanned: number },
  onProgress?: (scanned: number) => void
): Promise<void> {
  let entries: Dirent[]
  try {
    entries = await readdir(dir, { withFileTypes: true })
  } catch {
    // `if (!await dir.exists) return [];` — a
    // folder that vanished, or was never real, yields no images rather than an
    // error the batch would have to surface.
    return
  }
  for (const entry of entries) {
    const full = join(dir, entry.name)
    if (entry.isDirectory()) {
      // A symlinked directory's Dirent reports neither `isDirectory` nor
      // `isFile` here (Node does not resolve it), so it is naturally never
      // descended into — the same effect as Dart's explicit `followLinks: false`.
      await walk(full, images, state, onProgress)
      continue
    }
    if (!entry.isFile()) continue
    state.scanned += 1
    const ext = extname(entry.name).toLowerCase().replace('.', '')
    if (BULK_ANALYSIS_IMAGE_EXTENSIONS.includes(ext)) images.push(full)
    if (state.scanned % PROGRESS_CHUNK === 0) {
      onProgress?.(state.scanned)
      await new Promise<void>((resolve) => setImmediate(resolve))
    }
  }
}

/**
 * `a.toLowerCase.compareTo(b.toLowerCase)` —
 * Dart's `String.compareTo` is an ordinal (UTF-16 code unit) comparison, not
 * locale-aware, so `<`/`>` is used here rather than `localeCompare`, which
 * would reorder accented or punctuation-heavy filenames differently.
 */
export function compareImagePathsOrdinal(a: string, b: string): number {
  const la = a.toLowerCase()
  const lb = b.toLowerCase()
  if (la < lb) return -1
  if (la > lb) return 1
  return 0
}

/** `path.setExtension(imagePath, '.txt')`. */
export function siblingTextPath(imagePath: string): string {
  const dot = imagePath.lastIndexOf('.')
  const slash = Math.max(imagePath.lastIndexOf('/'), imagePath.lastIndexOf('\\'))
  if (dot <= slash) return `${imagePath}.txt`
  return `${imagePath.slice(0, dot)}.txt`
}

/** `savePromptToTextFile`: overwrites silently. */
export async function saveTextFile(imagePath: string, contents: string): Promise<void> {
  await writeFile(siblingTextPath(imagePath), contents, 'utf8')
}

/**
 * A thumbnail reader scoped to Bulk Analysis's eight extensions —
 * `FileService.readImageAsDataUrl` only serves the four Chat/Image Studio
 * upload extensions and must stay that way. TIFF has no native browser
 * decoder, so a `.tif`/`.tiff` result renders as a broken-image icon; that is
 * the platform's limit, not this reader's, and the grid's error affordance
 * already covers "this thumbnail has nothing to show".
 */
export async function readThumbnailDataUrl(filePath: string): Promise<string | null> {
  const ext = extname(filePath).toLowerCase()
  const mime = THUMBNAIL_MIME_BY_EXT[ext]
  if (mime === undefined) return null
  try {
    const bytes = await readFile(filePath)
    return `data:${mime};base64,${bytes.toString('base64')}`
  } catch {
    return null
  }
}
