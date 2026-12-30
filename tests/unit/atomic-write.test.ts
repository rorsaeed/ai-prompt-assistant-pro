import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  RENAME_RETRY_DELAYS_MS,
  writeFileAtomically,
  writeFileAtomicallySync
} from '../../src/main/atomic-write'
import { ConfigStore } from '../../src/main/config-store'
import type { AppPaths } from '../../src/main/paths'
import { PromptFavoritesStore } from '../../src/main/prompt-favorites'

// Windows refuses to rename over a file another process holds open (an antivirus scan, an
// indexer, a test reading config.json), with EPERM. In Electron's MAIN, deleting such a file
// only marks it for deletion: the name stays taken, so a rename right after the delete is
// refused too, and once the other process lets go there is no file at all. Node 24 deletes
// with POSIX semantics and cannot show that here, so these tests refuse renames themselves.
//
// A save still refused after the waits fails and
// keeps the old file. The target is never deleted to make room.
const refusals = vi.hoisted(() => ({ renames: 0, code: 'EPERM', removed: [] as string[] }))

const refusal = (): Error =>
  Object.assign(new Error(`${refusals.code}: operation refused, rename`), { code: refusals.code })

vi.mock('node:fs', async (importOriginal) => {
  const actual = await importOriginal<typeof import('node:fs')>()
  return {
    ...actual,
    renameSync: (from: string, to: string): void => {
      if (refusals.renames > 0) {
        refusals.renames -= 1
        throw refusal()
      }
      actual.renameSync(from, to)
    },
    rmSync: (path: string, options?: import('node:fs').RmOptions): void => {
      refusals.removed.push(path)
      actual.rmSync(path, options)
    }
  }
})

vi.mock('node:fs/promises', async (importOriginal) => {
  const actual = await importOriginal<typeof import('node:fs/promises')>()
  return {
    ...actual,
    rename: async (from: string, to: string): Promise<void> => {
      if (refusals.renames > 0) {
        refusals.renames -= 1
        throw refusal()
      }
      await actual.rename(from, to)
    },
    rm: async (path: string, options?: import('node:fs').RmOptions): Promise<void> => {
      refusals.removed.push(path)
      await actual.rm(path, options)
    }
  }
})

/** Every attempt of a rename: one after each wait, and the last one. */
const attempts = RENAME_RETRY_DELAYS_MS.length + 1

let dir: string
let target: string

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'apa-atomic-write-'))
  target = join(dir, 'config.json')
  writeFileSync(target, 'old')
  refusals.renames = 0
  refusals.code = 'EPERM'
  refusals.removed = []
})

afterEach(() => {
  refusals.renames = 0
  rmSync(dir, { recursive: true, force: true })
})

it('waits about a second in all before it gives up', () => {
  const total = RENAME_RETRY_DELAYS_MS.reduce((sum, delay) => sum + delay, 0)
  expect(total).toBeGreaterThanOrEqual(900)
  expect(total).toBeLessThanOrEqual(1_100)
})

describe.each([
  ['writeFileAtomicallySync', (path: string, text: string) => Promise.resolve().then(() => writeFileAtomicallySync(path, text))],
  ['writeFileAtomically', writeFileAtomically]
] as const)('%s', (_name, write) => {
  it('waits out a rename refused for a moment, and never deletes the file it replaces', async () => {
    refusals.renames = 2

    await write(target, 'new')

    expect(readFileSync(target, 'utf8')).toBe('new')
    expect(existsSync(`${target}.tmp`)).toBe(false)
    expect(refusals.removed).toEqual([])
  })

  it('goes through on the last attempt', async () => {
    refusals.renames = attempts - 1

    await write(target, 'new')

    expect(readFileSync(target, 'utf8')).toBe('new')
    expect(refusals.removed).toEqual([])
  })

  it('keeps the old file and fails the save when the refusals outlast the waits', async () => {
    refusals.renames = attempts

    await expect(write(target, 'new')).rejects.toMatchObject({ code: 'EPERM' })

    expect(readFileSync(target, 'utf8')).toBe('old')
    expect(refusals.removed).not.toContain(target)
    // The temp file is cleaned away, so nothing of the failed save is left behind.
    expect(existsSync(`${target}.tmp`)).toBe(false)
  })

  it('fails at once on a refusal that is not a hold, and keeps the old file', async () => {
    refusals.code = 'EXDEV'
    refusals.renames = 1

    await expect(write(target, 'new')).rejects.toMatchObject({ code: 'EXDEV' })

    expect(refusals.renames).toBe(0)
    expect(readFileSync(target, 'utf8')).toBe('old')
    expect(refusals.removed).not.toContain(target)
  })

  it('writes at once when nothing holds the file', async () => {
    await write(target, 'new')

    expect(readFileSync(target, 'utf8')).toBe('new')
    expect(refusals.removed).toEqual([])
  })
})

describe('a config.json save that fails', () => {
  function storeIn(folder: string): { store: ConfigStore; configFile: string } {
    const paths = { configFile: join(folder, 'config.json') } as AppPaths
    return { store: new ConfigStore(paths), configFile: paths.configFile }
  }

  it('keeps the file, takes the change back out of the live config, and lets the next save through', () => {
    // The store writes its own fresh config.json; the setup's removal is not the writer's.
    rmSync(target)
    refusals.removed = []
    const { store, configFile } = storeIn(dir)
    const live = store.get()
    const zoomBefore = live.ui_zoom
    const fileBefore = readFileSync(configFile, 'utf8')

    refusals.renames = attempts
    expect(() =>
      store.mutate((config) => {
        config.ui_zoom = 150
      })
    ).toThrow(/EPERM/)

    // The file is the old one, whole, and MAIN does not run on the setting that was not stored.
    expect(readFileSync(configFile, 'utf8')).toBe(fileBefore)
    expect(store.get()).toBe(live)
    expect(store.get().ui_zoom).toBe(zoomBefore)
    expect(refusals.removed).not.toContain(configFile)

    // The next save stores its own change only, not the one that failed.
    store.mutate((config) => {
      config.notify_sound = false
    })
    const stored = JSON.parse(readFileSync(configFile, 'utf8')) as {
      ui_zoom: number
      notify_sound: boolean
    }
    expect(stored.notify_sound).toBe(false)
    expect(stored.ui_zoom).toBe(zoomBefore)
  })
})

describe("the Prompts tab's favorites", () => {
  it('keep their file when its save is refused past the waits', async () => {
    const favorites = join(dir, 'prompt_favorites.json')
    const store = new PromptFavoritesStore(favorites)
    await store.save(['a', 'b'])
    const before = readFileSync(favorites, 'utf8')

    refusals.renames = attempts
    await expect(store.save(['a', 'b', 'c'])).rejects.toMatchObject({ code: 'EPERM' })

    expect(readFileSync(favorites, 'utf8')).toBe(before)
    expect(refusals.removed).not.toContain(favorites)
  })
})
