import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

/**
 * `ui_zoom`: the key that holds the interface size.
 *
 * `src/main/ipc/config.ts` imports `electron`, which does not exist under vitest. The
 * stub captures what `handle()` registers so the real patch handler (strict schema in,
 * `applyConfigPatch`, disk write) is the code under test.
 */
const ipcHandlers = new Map<string, (event: unknown, raw: unknown) => Promise<unknown>>()

vi.mock('electron', () => ({
  ipcMain: {
    handle: (channel: string, fn: (event: unknown, raw: unknown) => Promise<unknown>): void => {
      ipcHandlers.set(channel, fn)
    }
  },
  BrowserWindow: {
    getAllWindows: (): unknown[] => [],
    fromWebContents: (): null => null
  }
}))

import { configSchema, defaultConfig } from '@shared/config'
import { IPC, configPatchSchema, redactedConfigLikeSchema } from '@shared/ipc'
import { UI_ZOOM_DEFAULT, UI_ZOOM_MAX, UI_ZOOM_MIN, UI_ZOOM_PRESETS } from '@shared/ui-zoom'
import { ConfigStore } from '../../src/main/config-store'
import { registerConfig } from '../../src/main/ipc/config'
import type { IpcContext } from '../../src/main/ipc/context'
import type { AppPaths } from '../../src/main/paths'

let root: string

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'apa-ui-zoom-'))
  ipcHandlers.clear()
})

afterEach(() => {
  rmSync(root, { recursive: true, force: true })
})

function storeIn(dir: string): { store: ConfigStore; configFile: string } {
  mkdirSync(dir, { recursive: true })
  const paths = { configFile: join(dir, 'config.json') } as AppPaths
  return { store: new ConfigStore(paths), configFile: paths.configFile }
}

async function patchThroughIpc(store: ConfigStore, patch: unknown): Promise<unknown> {
  registerConfig({ config: store } as unknown as IpcContext)
  const handler = ipcHandlers.get(IPC.configPatch)
  if (handler === undefined) throw new Error('config:patch was not registered')
  return handler({ sender: { isDestroyed: () => true } }, patch)
}

describe('the ui_zoom key', () => {
  it('defaults to 100 on a new installation and in a file that never carried it', () => {
    expect(UI_ZOOM_DEFAULT).toBe(100)
    expect(defaultConfig().ui_zoom).toBe(100)
    expect(configSchema.parse({}).ui_zoom).toBe(100)
  })

  it('accepts every whole percentage inside the limits in a patch, and nothing else', () => {
    for (const size of [UI_ZOOM_MIN, ...UI_ZOOM_PRESETS, 120, 190, UI_ZOOM_MAX]) {
      expect(configPatchSchema.safeParse({ ui_zoom: size }).success, String(size)).toBe(true)
    }
    for (const bad of [UI_ZOOM_MIN - 1, UI_ZOOM_MAX + 1, 0, -100, 112.5, '125', '125%', null, true]) {
      expect(configPatchSchema.safeParse({ ui_zoom: bad }).success, String(bad)).toBe(false)
    }
  })

  it('is refused by the real handler before anything is written', async () => {
    const { store, configFile } = storeIn(join(root, 'refuse'))
    const before = readFileSync(configFile, 'utf8')
    await expect(patchThroughIpc(store, { ui_zoom: 500 })).rejects.toThrow()
    expect(readFileSync(configFile, 'utf8')).toBe(before)
    expect(store.get().ui_zoom).toBe(100)
  })

  it('travels the patch path to disk and back to the renderer', async () => {
    const { store, configFile } = storeIn(join(root, 'patch'))
    const redacted = redactedConfigLikeSchema.parse(await patchThroughIpc(store, { ui_zoom: 125 }))
    expect(redacted.ui_zoom).toBe(125)

    const onDisk = JSON.parse(readFileSync(configFile, 'utf8')) as Record<string, unknown>
    expect(onDisk['ui_zoom']).toBe(125)

    // A fresh store over the same file is what a restart sees.
    expect(storeIn(join(root, 'patch')).store.get().ui_zoom).toBe(125)
  })

  it('leaves the size alone when a patch does not name it', async () => {
    const { store } = storeIn(join(root, 'untouched'))
    await patchThroughIpc(store, { ui_zoom: 150 })
    await patchThroughIpc(store, { theme_name: 'forest' })
    expect(store.get().ui_zoom).toBe(150)
    expect(store.get().theme_name).toBe('forest')
  })

  it.each([
    ['out of range', 900],
    ['fractional', 112.5],
    ['text', '125%'],
    ['null', null]
  ])('reads a stored value that is %s as 100, keeping every other setting', (name, stored) => {
    const dir = join(root, `stored-${name.replace(/\s/g, '-')}`)
    mkdirSync(dir, { recursive: true })
    writeFileSync(
      join(dir, 'config.json'),
      JSON.stringify({ ui_zoom: stored, theme_name: 'forest', send_with_enter: true })
    )
    const config = storeIn(dir).store.get()
    expect(config.ui_zoom).toBe(100)
    // Not a parse failure: the rest of the file was honoured, not replaced by defaults.
    expect(config.theme_name).toBe('forest')
    expect(config.send_with_enter).toBe(true)
  })
})
