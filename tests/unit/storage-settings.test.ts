import { mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { configSchema, defaultConfig } from '@shared/config'
import { configPatchSchema } from '@shared/ipc/config'

/**
 * the two Storage & data keys (`temp_auto_clean_days`, `default_save_folder`) and
 * the default save folder reaching every save dialog. With no folder, or one that has gone, a
 * dialog gets exactly the options it always did.
 */

const electron = vi.hoisted(() => ({
  showSaveDialog: vi.fn(async (..._args: unknown[]) => ({ canceled: true, filePath: undefined as string | undefined })),
  showOpenDialog: vi.fn(async (..._args: unknown[]) => ({ canceled: true, filePaths: [] as string[] })),
  handlers: new Map<string, (event: unknown, raw: unknown) => Promise<unknown>>()
}))

vi.mock('electron', () => ({
  dialog: { showSaveDialog: electron.showSaveDialog, showOpenDialog: electron.showOpenDialog },
  shell: { showItemInFolder: vi.fn(), openPath: vi.fn() },
  ipcMain: {
    handle: (channel: string, fn: (event: unknown, raw: unknown) => Promise<unknown>) => {
      electron.handlers.set(channel, fn)
    }
  },
  BrowserWindow: { fromWebContents: () => null }
}))

const { FileService } = await import('../../src/main/files')
const { pathsForRoot } = await import('../../src/main/paths')
const { saveDialogDefaultPath, saveFolderDefaultPath } = await import('../../src/main/save-folder')

const here = dirname(fileURLToPath(import.meta.url))

describe('the Storage & data config keys', () => {
  it('default to today’s behaviour from an empty object and in defaultConfig', () => {
    const parsed = configSchema.parse({})
    expect(parsed.temp_auto_clean_days).toBe(0)
    expect(parsed.default_save_folder).toBeNull()
    expect(defaultConfig().temp_auto_clean_days).toBe(0)
    expect(defaultConfig().default_save_folder).toBeNull()
  })

  it('default from a config written before this prompt set', () => {
    const fixture = JSON.parse(
      readFileSync(join(here, '..', 'fixtures', 'older-config', 'config.json'), 'utf8')
    ) as Record<string, unknown>
    expect(fixture).not.toHaveProperty('temp_auto_clean_days')
    expect(fixture).not.toHaveProperty('default_save_folder')
    expect(configSchema.parse(fixture)).toMatchObject({ temp_auto_clean_days: 0, default_save_folder: null })
  })

  it('read a bad value as the default, never failing the parse', () => {
    for (const bad of [5, -1, '7', 7.5, null, true]) {
      expect(configSchema.parse({ temp_auto_clean_days: bad }).temp_auto_clean_days).toBe(0)
    }
    for (const bad of ['', 42, false, ['C:\\x']]) {
      expect(configSchema.parse({ default_save_folder: bad }).default_save_folder).toBeNull()
    }
  })

  it('keep a good value', () => {
    for (const days of [0, 1, 7, 30] as const) {
      expect(configSchema.parse({ temp_auto_clean_days: days }).temp_auto_clean_days).toBe(days)
    }
    expect(configSchema.parse({ default_save_folder: 'D:\\Saves' }).default_save_folder).toBe('D:\\Saves')
  })

  it('patch the clean-up age, and only clear the save folder: the renderer never sends a path', () => {
    expect(configPatchSchema.safeParse({ temp_auto_clean_days: 30 }).success).toBe(true)
    expect(configPatchSchema.safeParse({ temp_auto_clean_days: 5 }).success).toBe(false)
    expect(configPatchSchema.safeParse({ default_save_folder: null }).success).toBe(true)
    expect(configPatchSchema.safeParse({ default_save_folder: 'C:\\Windows' }).success).toBe(false)
  })
})

describe('saveDialogDefaultPath', () => {
  const exists = (): boolean => true
  const gone = (): boolean => false

  it('puts the suggested name in the folder when it is set and exists', () => {
    expect(saveDialogDefaultPath('a.png', 'D:\\Saves', exists)).toBe(join('D:\\Saves', 'a.png'))
  })

  it('returns exactly the suggested name with no folder, an empty one, or one that has gone', () => {
    expect(saveDialogDefaultPath('a.png', null, exists)).toBe('a.png')
    expect(saveDialogDefaultPath('a.png', undefined, exists)).toBe('a.png')
    expect(saveDialogDefaultPath('a.png', '', exists)).toBe('a.png')
    expect(saveDialogDefaultPath('a.png', 'D:\\Gone', gone)).toBe('a.png')
  })

  it('leaves an absolute suggestion alone', () => {
    const absolute = join(tmpdir(), 'chosen.png')
    expect(saveDialogDefaultPath(absolute, 'D:\\Saves', exists)).toBe(absolute)
  })

  it('gives a folder picker the folder only when it exists', () => {
    expect(saveFolderDefaultPath('D:\\Saves', exists)).toBe('D:\\Saves')
    expect(saveFolderDefaultPath('D:\\Gone', gone)).toBeUndefined()
    expect(saveFolderDefaultPath(null, exists)).toBeUndefined()
  })
})

describe('the save dialogs', () => {
  let base: string
  let folder: string | null
  let saveFolder: string

  beforeEach(() => {
    base = mkdtempSync(join(tmpdir(), 'apa-save-folder-'))
    saveFolder = join(base, 'saves')
    mkdirSync(saveFolder)
    folder = null
    electron.showSaveDialog.mockClear()
  })

  afterEach(() => {
    rmSync(base, { recursive: true, force: true })
  })

  function lastOptions(): { defaultPath?: string; title?: string } {
    const call = electron.showSaveDialog.mock.calls.at(-1)
    return (call?.at(-1) ?? {}) as { defaultPath?: string; title?: string }
  }

  it('start in the default save folder when it is set and exists, with the same name', async () => {
    const files = new FileService(pathsForRoot(join(base, 'root')), () => folder)
    folder = saveFolder
    await files.saveExport(null, 'chat.txt', 'hello', 'txt')
    expect(lastOptions().defaultPath).toBe(join(saveFolder, 'chat.txt'))
    await files.saveExport(null, 'notes.md', '# hi', 'md')
    expect(lastOptions().defaultPath).toBe(join(saveFolder, 'notes.md'))
  })

  it('keep today’s options when the folder is null or missing', async () => {
    const files = new FileService(pathsForRoot(join(base, 'root')), () => folder)
    await files.saveExport(null, 'chat.txt', 'hello', 'txt')
    expect(lastOptions()).toEqual({ defaultPath: 'chat.txt', filters: [{ name: 'TXT', extensions: ['txt'] }] })
    folder = join(base, 'removed')
    await files.saveExport(null, 'other.txt', 'hello', 'txt')
    expect(lastOptions().defaultPath).toBe('other.txt')
  })

  it('reads the folder at each dialog, so a change applies at once', async () => {
    const files = new FileService(pathsForRoot(join(base, 'root')), () => folder)
    await files.saveExport(null, 'a.json', '{}', 'json')
    expect(lastOptions().defaultPath).toBe('a.json')
    folder = saveFolder
    await files.saveExport(null, 'a.json', '{}', 'json')
    expect(lastOptions().defaultPath).toBe(join(saveFolder, 'a.json'))
  })

  it('a service built without the folder behaves as it always did', async () => {
    const files = new FileService(pathsForRoot(join(base, 'root')))
    await files.saveExport(null, 'chat.txt', 'hello', 'txt')
    expect(lastOptions().defaultPath).toBe('chat.txt')
  })
})
