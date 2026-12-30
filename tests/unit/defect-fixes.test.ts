import {
  mkdtempSync,
  readFileSync,
  readdirSync,
  rmSync,
  writeFileSync
} from 'node:fs'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { IPC } from '@shared/ipc'
import { PromptFavoritesStore } from '../../src/main/prompt-favorites'
import { stripBom } from '../../src/main/strip-bom'
import { SystemPromptStore } from '../../src/main/system-prompts'
import type { AppPaths } from '../../src/main/paths'

/**
 * The defects the replica policy forced into the shipped code.
 *
 * Every case here fails against the behaviour that shipped before this prompt.
 * The PromptFill store's half (DEFECT-44, DEFECT-45) and the calendar-day
 * labels (D-31) are covered where those units already have suites:
 * `prompt-fill-domain.test.ts`, `prompt-fill-explore-banks.test.tsx` and
 * `chat-logic.test.ts`.
 */

let root: string

function makePaths(dir: string): AppPaths {
  return {
    root: dir,
    dataDir: dir,
    tempImagesDir: join(dir, 'temp_images'),
    tempVideosDir: join(dir, 'temp_videos'),
    mediaToolsDir: join(dir, 'media_tools'),
    appSupportDir: join(dir, 'support'),
    databaseFile: join(dir, 'conversations.db'),
    configFile: join(dir, 'config.json'),
    systemPromptsFile: join(dir, 'system_prompts.json'),
    systemPromptUsageFile: join(dir, 'system_prompt_usage.json'),
    promptFavoritesFile: join(dir, 'prompt_favorites.json')
  }
}

/** A leading U+FEFF + `text`, i.e. what PowerShell 5.1's `Set-Content` writes. */
function withBom(text: string): string {
  return `\uFEFF${text}`
}

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'apa-'))
})

afterEach(() => {
  rmSync(root, { recursive: true, force: true })
  vi.restoreAllMocks()
})

// ══════════════════════════════════════════════════════════
// The BOM class
// ══════════════════════════════════════════════════════════

describe('stripBom', () => {
  it('drops only a leading U+FEFF', () => {
    expect(stripBom('﻿{}')).toBe('{}')
    expect(stripBom('{}')).toBe('{}')
    expect(stripBom('')).toBe('')
    // Anywhere but offset 0 it is ZERO WIDTH NO-BREAK SPACE, and Dart keeps it.
    expect(stripBom('a﻿b')).toBe('a﻿b')
    expect(stripBom('﻿﻿{}')).toBe('﻿{}')
  })
})

describe('SystemPromptStore survives a byte-order mark', () => {
  it('loads BOM-prefixed custom prompts instead of answering {}', () => {
    const paths = makePaths(root)
    writeFileSync(
      paths.systemPromptsFile,
      withBom(
        JSON.stringify({
          Reviewer: { content: 'Review this', category: 'Custom', types: [], examples: [] }
        })
      ),
      'utf8'
    )
    const store = new SystemPromptStore(paths)
    expect(store.loadCustom()['Reviewer']?.content).toBe('Review this')
  })

  it('loads BOM-prefixed usage instead of answering empty', () => {
    const paths = makePaths(root)
    writeFileSync(
      paths.systemPromptUsageFile,
      withBom(JSON.stringify({ version: 1, favorites: ['Reviewer'], recent: ['Reviewer'] })),
      'utf8'
    )
    const store = new SystemPromptStore(paths)
    expect(store.loadUsage()).toEqual({ favorites: ['Reviewer'], recent: ['Reviewer'] })
  })

  it('a save after a BOM-prefixed load keeps the other prompts', () => {
    // The data-loss shape: the failed read used to answer `{}` and the next
    // `saveCustom` wrote that `{}` back over the file with one entry in it.
    const paths = makePaths(root)
    writeFileSync(
      paths.systemPromptsFile,
      withBom(JSON.stringify({ Keep: 'first', Also: 'second' })),
      'utf8'
    )
    const store = new SystemPromptStore(paths)
    store.saveCustom('Added', { content: 'third', category: 'Custom', types: [], examples: [] })

    const reloaded = new SystemPromptStore(paths).loadCustom()
    expect(Object.keys(reloaded).sort()).toEqual(['Added', 'Also', 'Keep'])
  })
})

describe('PromptFavoritesStore', () => {
  it('reads a BOM-prefixed favourites file', async () => {
    const file = join(root, 'prompt_favorites.json')
    writeFileSync(file, withBom(JSON.stringify(['General:one'])), 'utf8')
    expect(await new PromptFavoritesStore(file).load()).toEqual(['General:one'])
  })

  it('reads a missing or malformed file as no favourites, and saves each id once', async () => {
    const file = join(root, 'data', 'prompt_favorites.json')
    const store = new PromptFavoritesStore(file)
    expect(await store.load()).toEqual([])
    await store.save(['b', 'a', 'b', ' '])
    expect(await store.load()).toEqual(['a', 'b'])
    writeFileSync(file, '{"not":"a list"}', 'utf8')
    expect(await store.load()).toEqual([])
  })
})

// ══════════════════════════════════════════════════════════
// The dead and mis-wired prompt channels
// ══════════════════════════════════════════════════════════

describe('IPC channel constants', () => {
  const channels = Object.entries(IPC) as [string, string][]

  it('has no dead prompts:import or prompts:export constant', () => {
    expect(Object.keys(IPC)).not.toContain('promptsImport')
    expect(Object.values(IPC)).not.toContain('prompts:import')
    expect(Object.values(IPC)).not.toContain('prompts:export')
  })

  /**
   * The gate `prompts:import` slipped through: a channel constant that neither
   * side uses is a claim about the API surface that nothing backs.
   */
  it('every constant is referenced by MAIN and by the preload allow-list', () => {
    const mainSource = [
      ...readdirSync('src/main/ipc').map((file) => readFileSync(`src/main/ipc/${file}`, 'utf8')),
      readFileSync('src/main/index.ts', 'utf8')
    ].join('\n')
    const preloadSource = readFileSync('src/preload/index.ts', 'utf8')

    const unusedInMain = channels.filter(([key]) => !mainSource.includes(`IPC.${key}`))
    const unusedInPreload = channels.filter(([key]) => !preloadSource.includes(`IPC.${key}`))

    expect(unusedInMain.map(([key]) => key)).toEqual([])
    expect(unusedInPreload.map(([key]) => key)).toEqual([])
  })

  it('has no duplicate channel strings', () => {
    expect(new Set(Object.values(IPC)).size).toBe(channels.length)
  })
})
