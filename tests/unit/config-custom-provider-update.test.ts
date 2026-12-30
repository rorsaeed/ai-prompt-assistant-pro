import { mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

/**
 * `updateCustomProvider`, the one patch field that edits a custom provider's
 * display name and colour. The real handler is the code under test — strict schema in, the
 * refusals checked before anything is applied, `applyConfigPatch`, the disk write — through the
 * same `electron` stub `design-style-config.test.ts` uses.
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

import { providerLabel } from '@shared/config'
import { CUSTOM_PROVIDER_COLORS, customProviderNameProblem } from '@shared/custom-providers'
import { IPC, configPatchSchema, redactedConfigLikeSchema } from '@shared/ipc'
import { ConfigStore } from '../../src/main/config-store'
import { registerConfig } from '../../src/main/ipc/config'
import type { IpcContext } from '../../src/main/ipc/context'
import type { AppPaths } from '../../src/main/paths'

const CUSTOM = 'My Server'
const SECRET = 'sk-test-never-crosses-the-bridge'

let root: string

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'apa-custom-provider-'))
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

async function call(store: ConfigStore, channel: string, payload: unknown): Promise<unknown> {
  registerConfig({ config: store } as unknown as IpcContext)
  const handler = ipcHandlers.get(channel)
  if (handler === undefined) throw new Error(`${channel} was not registered`)
  return handler({ sender: { isDestroyed: () => true } }, payload)
}

/** A store holding one custom provider with a saved key, chosen as the active provider. */
async function seeded(name: string): Promise<{ store: ConfigStore; configFile: string }> {
  const seededStore = storeIn(join(root, name))
  await call(seededStore.store, IPC.configPatch, { addCustomProvider: { name: CUSTOM, baseUrl: 'http://localhost:8080' } })
  await call(seededStore.store, IPC.configSetProviderApiKey, { provider: CUSTOM, key: SECRET })
  await call(seededStore.store, IPC.configPatch, { api_provider: CUSTOM })
  return seededStore
}

describe('updateCustomProvider through the real patch handler', () => {
  it('renames and recolours a custom provider, and its id stays', async () => {
    const { store, configFile } = await seeded('rename')
    const redacted = redactedConfigLikeSchema.parse(
      await call(store, IPC.configPatch, {
        updateCustomProvider: { id: CUSTOM, displayName: '  Studio Box ', color: 0xff14b8a6 }
      })
    )
    expect(redacted.custom_providers?.[CUSTOM]).toEqual({ display_name: 'Studio Box', color: 0xff14b8a6 })
    expect(providerLabel(CUSTOM, redacted.custom_providers)).toBe('Studio Box')

    // The record key, the provider's settings, the visible list and the active choice keep the id.
    const config = store.get()
    expect(Object.keys(config.custom_providers ?? {})).toEqual([CUSTOM])
    expect(config.providers[CUSTOM]?.api_base_url).toBe('http://localhost:8080')
    expect(config.providers[CUSTOM]?.api_key).toBe(SECRET)
    expect(config.visible_providers).toContain(CUSTOM)
    expect(config.api_provider).toBe(CUSTOM)

    // On disk, and through a restart.
    const onDisk = JSON.parse(readFileSync(configFile, 'utf8')) as { custom_providers: Record<string, unknown> }
    expect(onDisk.custom_providers[CUSTOM]).toEqual({ display_name: 'Studio Box', color: 0xff14b8a6 })
    expect(storeIn(join(root, 'rename')).store.get().custom_providers?.[CUSTOM]?.display_name).toBe('Studio Box')
  })

  it('changes only what the patch names', async () => {
    const { store } = await seeded('partial')
    await call(store, IPC.configPatch, { updateCustomProvider: { id: CUSTOM, color: 0xff8b5cf6 } })
    expect(store.get().custom_providers?.[CUSTOM]).toEqual({ display_name: CUSTOM, color: 0xff8b5cf6 })
    await call(store, IPC.configPatch, { updateCustomProvider: { id: CUSTOM, displayName: 'Box' } })
    expect(store.get().custom_providers?.[CUSTOM]).toEqual({ display_name: 'Box', color: 0xff8b5cf6 })
  })

  it('refuses an unknown id, a built-in and a CLI engine before anything is written', async () => {
    const { store, configFile } = await seeded('unknown')
    const before = readFileSync(configFile, 'utf8')
    for (const id of ['Nobody', 'OpenAI', 'cli:codex', 'my server', '__proto__', 'toString']) {
      await expect(
        call(store, IPC.configPatch, { updateCustomProvider: { id, displayName: 'Anything' } }),
        id
      ).rejects.toThrow('There is no custom provider with this id.')
    }
    expect(readFileSync(configFile, 'utf8')).toBe(before)
  })

  it("refuses a blank name and another provider's name, leaving the file alone", async () => {
    const { store, configFile } = await seeded('names')
    await call(store, IPC.configPatch, { addCustomProvider: { name: 'Other', baseUrl: 'http://localhost:9090' } })
    const before = readFileSync(configFile, 'utf8')
    const refusals: [string, string][] = [
      ['', 'Name is required'],
      ['   ', 'Name is required'],
      ['OpenAI', 'A provider with this name already exists'],
      ['openai', 'A provider with this name already exists'],
      ['Local Enhancer', 'A provider with this name already exists'],
      ['other', 'A provider with this name already exists']
    ]
    for (const [name, message] of refusals) {
      await expect(
        call(store, IPC.configPatch, { updateCustomProvider: { id: CUSTOM, displayName: name } }),
        name
      ).rejects.toThrow(message)
    }
    expect(readFileSync(configFile, 'utf8')).toBe(before)

    // A name another provider took through an edit is taken too.
    await call(store, IPC.configPatch, { updateCustomProvider: { id: 'Other', displayName: 'Studio Box' } })
    await expect(
      call(store, IPC.configPatch, { updateCustomProvider: { id: CUSTOM, displayName: 'studio box' } })
    ).rejects.toThrow('A provider with this name already exists')
    // Its own id is always its own.
    await call(store, IPC.configPatch, { updateCustomProvider: { id: CUSTOM, displayName: 'MY SERVER' } })
    expect(store.get().custom_providers?.[CUSTOM]?.display_name).toBe('MY SERVER')
  })

  it('never carries a key, a URL or anything else, and the redacted config never holds the key', async () => {
    const { store } = await seeded('no-key')
    for (const extra of [{ apiKey: SECRET }, { api_key: SECRET }, { baseUrl: 'http://evil' }, { newId: 'x' }]) {
      expect(
        configPatchSchema.safeParse({ updateCustomProvider: { id: CUSTOM, ...extra } }).success,
        JSON.stringify(extra)
      ).toBe(false)
    }
    for (const color of [-1, 0x1_0000_0000, 1.5, Number.NaN]) {
      expect(configPatchSchema.safeParse({ updateCustomProvider: { id: CUSTOM, color } }).success, String(color)).toBe(
        false
      )
    }
    const redacted = await call(store, IPC.configPatch, {
      updateCustomProvider: { id: CUSTOM, displayName: 'Studio Box', color: CUSTOM_PROVIDER_COLORS[3]!.value }
    })
    expect(JSON.stringify(redacted)).not.toContain(SECRET)
    expect(redactedConfigLikeSchema.parse(redacted).providers[CUSTOM]?.has_api_key).toBe(true)
    expect(store.get().providers[CUSTOM]?.api_key).toBe(SECRET)
  })
})

describe('customProviderNameProblem', () => {
  const others = [
    { id: 'OpenAI', label: 'OpenAI' },
    { id: 'local_enhancer', label: 'Local Enhancer' }
  ]

  it('allows a fresh name, its own id and its own name in another case', () => {
    expect(customProviderNameProblem('Studio Box', CUSTOM, others)).toBeNull()
    expect(customProviderNameProblem(CUSTOM, CUSTOM, others)).toBeNull()
    expect(customProviderNameProblem(' my server ', CUSTOM, others)).toBeNull()
  })

  it("refuses a blank name and another provider's id or shown name", () => {
    expect(customProviderNameProblem(' ', CUSTOM, others)).toBe('Name is required')
    expect(customProviderNameProblem('local_enhancer', CUSTOM, others)).toBe('A provider with this name already exists')
    expect(customProviderNameProblem('LOCAL ENHANCER', CUSTOM, others)).toBe('A provider with this name already exists')
  })
})
