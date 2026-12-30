import { writeFile } from 'node:fs/promises'
import { extname } from 'node:path'
import type { BrowserWindow } from 'electron'
import { saveDialogDefaultPath } from './save-folder'
import { showSaveDialog } from './dialogs'

const VALID_EXTENSIONS = new Set(['jpg', 'jpeg', 'png', 'gif', 'webp', 'mp4', 'webm'])

/** Mirrors `_mediaExtFromUrl`; unknown/missing extensions deliberately become jpg. */
export function promptLibraryMediaExtension(url: string): string {
  try {
    const extension = extname(new URL(url).pathname).slice(1).toLowerCase()
    if (VALID_EXTENSIONS.has(extension)) return extension
  } catch {
    // The URL validator below reports the actionable error.
  }
  return 'jpg'
}

function validatedRemoteUrl(value: string): URL {
  const url = new URL(value)
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    throw new Error(`Refusing to download a ${url.protocol} URL`)
  }
  return url
}

async function downloadBytes(value: string): Promise<Uint8Array> {
  const url = validatedRemoteUrl(value)
  const response = await fetch(url, { redirect: 'follow' })
  if (!response.ok) throw new Error(`HTTP ${response.status}`)
  return new Uint8Array(await response.arrayBuffer())
}

export class PromptLibraryMediaService {
  /** `saveFolder` reads `default_save_folder` at each save dialog. */
  constructor(private readonly saveFolder: () => string | null = () => null) {}

  /** Downloads first, then opens the save picker, matching the Flutter action order. */
  async saveMedia(window: BrowserWindow | null, url: string): Promise<string | null> {
    const extension = promptLibraryMediaExtension(url)
    const stamp = Date.now()
    const bytes = await downloadBytes(url)
    const options = {
      title: 'Save media',
      defaultPath: saveDialogDefaultPath(`library_media_${stamp}.${extension}`, this.saveFolder())
    }
    const result = await showSaveDialog(window, options)
    if (result.canceled || !result.filePath) return null
    await writeFile(result.filePath, bytes)
    return result.filePath
  }
}
