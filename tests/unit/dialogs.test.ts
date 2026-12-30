import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

/**
 * since Electron 43 a dialog that names no folder opens in Downloads and Windows no longer
 * brings back the last folder. `src/main/dialogs.ts` remembers the folder of the last choice for the
 * session; a dialog that names a folder of its own keeps it.
 */

const electron = vi.hoisted(() => ({
  showSaveDialog: vi.fn(async (..._args: unknown[]) => ({ canceled: true, filePath: undefined as string | undefined })),
  showOpenDialog: vi.fn(async (..._args: unknown[]) => ({ canceled: true, filePaths: [] as string[] }))
}))

vi.mock('electron', () => ({
  dialog: { showSaveDialog: electron.showSaveDialog, showOpenDialog: electron.showOpenDialog }
}))

type Dialogs = typeof import('../../src/main/dialogs')
let showOpenDialog: Dialogs['showOpenDialog']
let showSaveDialog: Dialogs['showSaveDialog']

let root: string
let photos: string
let exports: string

function lastOptions(fn: typeof electron.showOpenDialog | typeof electron.showSaveDialog): { defaultPath?: string } {
  return fn.mock.calls.at(-1)?.at(-1) as { defaultPath?: string }
}

beforeEach(async () => {
  // A fresh copy of the module each time: the folder it remembers lives in it.
  vi.resetModules()
  ;({ showOpenDialog, showSaveDialog } = await import('../../src/main/dialogs'))
  electron.showOpenDialog.mockClear()
  electron.showSaveDialog.mockClear()
  root = mkdtempSync(join(tmpdir(), 'apa-dialogs-'))
  photos = mkdtempSync(join(root, 'photos-'))
  exports = mkdtempSync(join(root, 'exports-'))
})

afterEach(() => {
  rmSync(root, { recursive: true, force: true })
})

describe('the remembered dialog folder', () => {
  it('leaves the first dialog exactly as asked', async () => {
    await showOpenDialog(null, { properties: ['openFile'] })
    await showSaveDialog(null, { defaultPath: 'image.png' })
    expect(lastOptions(electron.showOpenDialog).defaultPath).toBeUndefined()
    expect(lastOptions(electron.showSaveDialog).defaultPath).toBe('image.png')
  })

  it('starts the next dialog in the folder of the file last opened', async () => {
    electron.showOpenDialog.mockResolvedValueOnce({ canceled: false, filePaths: [join(photos, 'a.png'), join(exports, 'b.png')] })
    await showOpenDialog(null, { properties: ['openFile', 'multiSelections'] })
    await showOpenDialog(null, { properties: ['openFile'] })
    expect(lastOptions(electron.showOpenDialog).defaultPath).toBe(photos)
    await showSaveDialog(null, { defaultPath: 'image.png' })
    expect(lastOptions(electron.showSaveDialog).defaultPath).toBe(join(photos, 'image.png'))
  })

  it('remembers a chosen folder itself, and the folder a file was saved in', async () => {
    electron.showOpenDialog.mockResolvedValueOnce({ canceled: false, filePaths: [exports] })
    await showOpenDialog(null, { properties: ['openDirectory'] })
    await showSaveDialog(null, {})
    expect(lastOptions(electron.showSaveDialog).defaultPath).toBe(exports)

    electron.showSaveDialog.mockResolvedValueOnce({ canceled: false, filePath: join(photos, 'out.mp4') })
    await showSaveDialog(null, { defaultPath: 'out.mp4' })
    await showOpenDialog(null, { properties: ['openFile'] })
    expect(lastOptions(electron.showOpenDialog).defaultPath).toBe(photos)
  })

  it('never moves a dialog that names its own folder', async () => {
    electron.showOpenDialog.mockResolvedValueOnce({ canceled: false, filePaths: [join(photos, 'a.png')] })
    await showOpenDialog(null, { properties: ['openFile'] })
    await showSaveDialog(null, { defaultPath: join(exports, 'image.png') })
    await showOpenDialog(null, { properties: ['openDirectory'], defaultPath: exports })
    expect(lastOptions(electron.showSaveDialog).defaultPath).toBe(join(exports, 'image.png'))
    expect(lastOptions(electron.showOpenDialog).defaultPath).toBe(exports)
  })

  it('forgets nothing on a cancel, and drops a folder that has gone', async () => {
    electron.showOpenDialog.mockResolvedValueOnce({ canceled: false, filePaths: [join(photos, 'a.png')] })
    await showOpenDialog(null, { properties: ['openFile'] })
    await showOpenDialog(null, { properties: ['openFile'] })
    await showOpenDialog(null, { properties: ['openFile'] })
    expect(lastOptions(electron.showOpenDialog).defaultPath).toBe(photos)

    rmSync(photos, { recursive: true, force: true })
    await showSaveDialog(null, { defaultPath: 'image.png' })
    expect(lastOptions(electron.showSaveDialog).defaultPath).toBe('image.png')
  })

  it('passes the window when there is one', async () => {
    const window = {} as Electron.BrowserWindow
    await showOpenDialog(window, { properties: ['openFile'] })
    expect(electron.showOpenDialog.mock.calls.at(-1)?.[0]).toBe(window)
  })
})
