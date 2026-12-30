import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

/**
 * `design_style`: the key that names the active visual identity.
 *
 * `src/main/ipc/config.ts` imports `electron`, which does not exist under
 * vitest. The stub captures what `handle()` registers so the real patch handler
 * — strict schema in, `applyConfigPatch`, disk write — is the code under test.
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

import {
  DESIGN_CHOICES,
  DESIGN_STYLES,
  configSchema,
  defaultConfig,
  skinOf,
  structuralDesignOf
} from '@shared/config'
import { IPC, configPatchSchema, redactedConfigLikeSchema } from '@shared/ipc'
import { ConfigStore } from '../../src/main/config-store'
import { registerConfig } from '../../src/main/ipc/config'
import type { IpcContext } from '../../src/main/ipc/context'
import type { AppPaths } from '../../src/main/paths'

let root: string

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'apa-design-style-'))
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

describe('the design_style key', () => {
  it('names exactly the two designs and defaults to Signal', () => {
    expect(DESIGN_STYLES).toEqual(['signal', 'workbench'])
    expect(defaultConfig().design_style).toBe('signal')
    expect(configSchema.parse({}).design_style).toBe('signal')
  })

  it('offers the two designs and the Stitch skin, which wears Signal', () => {
    expect(DESIGN_CHOICES).toEqual(['signal', 'workbench', 'stitch'])
    expect(structuralDesignOf('stitch')).toBe('signal')
    expect(skinOf('stitch')).toBe('stitch')
    for (const design of DESIGN_STYLES) {
      expect(structuralDesignOf(design)).toBe(design)
      expect(skinOf(design)).toBeNull()
    }
  })

  it('accepts any design or skin in a patch and rejects anything else', () => {
    for (const choice of DESIGN_CHOICES) {
      expect(configPatchSchema.safeParse({ design_style: choice }).success).toBe(true)
    }
    for (const bad of ['Stitch', 'classic', 'Signal', 'WORKBENCH', '', 'dark', 1, null, true]) {
      expect(configPatchSchema.safeParse({ design_style: bad }).success, String(bad)).toBe(false)
    }
  })

  it('is refused by the real handler before anything is written', async () => {
    const { store, configFile } = storeIn(join(root, 'refuse'))
    const before = readFileSync(configFile, 'utf8')
    await expect(patchThroughIpc(store, { design_style: 'neon' })).rejects.toThrow()
    expect(readFileSync(configFile, 'utf8')).toBe(before)
    expect(store.get().design_style).toBe('signal')
  })

  it('travels the patch path to disk and back to the renderer', async () => {
    const { store, configFile } = storeIn(join(root, 'patch'))
    const redacted = redactedConfigLikeSchema.parse(
      await patchThroughIpc(store, { design_style: 'workbench' })
    )
    expect(redacted.design_style).toBe('workbench')

    const onDisk = JSON.parse(readFileSync(configFile, 'utf8')) as Record<string, unknown>
    expect(onDisk['design_style']).toBe('workbench')

    // A fresh store over the same file is what a restart sees.
    expect(storeIn(join(root, 'patch')).store.get().design_style).toBe('workbench')
  })

  it('carries the Stitch skin to disk and through a restart', async () => {
    const { store, configFile } = storeIn(join(root, 'stitch'))
    const redacted = redactedConfigLikeSchema.parse(
      await patchThroughIpc(store, { design_style: 'stitch' })
    )
    expect(redacted.design_style).toBe('stitch')
    const onDisk = JSON.parse(readFileSync(configFile, 'utf8')) as Record<string, unknown>
    expect(onDisk['design_style']).toBe('stitch')
    expect(storeIn(join(root, 'stitch')).store.get().design_style).toBe('stitch')
  })

  it('leaves the design alone when a patch does not name it', async () => {
    const { store } = storeIn(join(root, 'untouched'))
    await patchThroughIpc(store, { design_style: 'workbench' })
    await patchThroughIpc(store, { theme_name: 'forest' })
    expect(store.get().design_style).toBe('workbench')
    expect(store.get().theme_name).toBe('forest')
  })

  it('never lets a Free-route patch point the provider at the removed relay', async () => {
    const { store } = storeIn(join(root, 'free-route'))
    for (const route of ['groq', 'ollama', 'nvidia', 'gemini', 'pollinations']) {
      await patchThroughIpc(store, { freeRoute: route })
      const free = store.get().providers['Free']
      expect(free?.free_route, route).toBe('pollinations')
      expect(free?.api_base_url, route).toBe('https://text.pollinations.ai/openai')
    }
  })

  it('falls back to Signal for a stored value it does not know, keeping every other setting', () => {
    const dir = join(root, 'unknown')
    mkdirSync(dir, { recursive: true })
    writeFileSync(
      join(dir, 'config.json'),
      JSON.stringify({ design_style: 'neon', theme_name: 'forest', send_with_enter: true })
    )
    const config = storeIn(dir).store.get()
    expect(config.design_style).toBe('signal')
    // Not a parse failure: the rest of the file was honoured, not replaced by defaults.
    expect(config.theme_name).toBe('forest')
    expect(config.send_with_enter).toBe(true)
  })
})
