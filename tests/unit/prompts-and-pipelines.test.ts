import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { SystemPromptStore } from '../../src/main/system-prompts'
import type { AppPaths } from '../../src/main/paths'
import {
  buildAnalyzePrompt,
  buildClarificationsPrompt,
  parseAnalyzerJson,
  sanitizeRefinedPrompt
} from '../../src/main/providers/pipelines'

vi.mock('electron', () => ({
  app: {
    getAppPath: () => process.cwd()
  }
}))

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

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'apa-prompts-'))
})

afterEach(() => {
  rmSync(root, { recursive: true, force: true })
})

describe('SystemPromptStore', () => {
  it('reads the bundled predefined catalog', () => {
    const store = new SystemPromptStore(makePaths(root))
    const predefined = store.loadPredefined()
    expect(Object.keys(predefined).length).toBeGreaterThan(0)
    // Every prompt carries the category it was nested under.
    for (const [category, prompts] of Object.entries(predefined)) {
      for (const record of Object.values(prompts)) {
        expect(record.category).toBe(category)
      }
    }
  })

  it('ships the modes the automatic system prompt chooses from, and the default prompt', () => {
    const predefined = new SystemPromptStore(makePaths(root)).loadPredefined()
    expect(Object.keys(predefined['Prompt Modes'] ?? {})).toEqual(['T2V', 'T2I', 'I2V', 'I2I', 'V2V', 'V2I'])
    expect(predefined['General']?.['Default Image-to-Prompt']?.content).toBe('Describe this image in detail.')
  })

  it('round-trips a custom prompt', () => {
    const paths = makePaths(root)
    const store = new SystemPromptStore(paths)
    store.saveCustom('Mine', {
      content: 'body',
      category: 'Custom',
      types: ['T2I'],
      examples: ['an example']
    })
    expect(store.loadCustom()['Mine']).toEqual({
      content: 'body',
      category: 'Custom',
      types: ['T2I'],
      examples: ['an example']
    })
    store.deleteCustom('Mine')
    expect(store.loadCustom()['Mine']).toBeUndefined()
  })

  it('migrates the legacy flat name → content shape', () => {
    const paths = makePaths(root)
    writeFileSync(paths.systemPromptsFile, JSON.stringify({ Old: 'just a string' }), 'utf8')
    const store = new SystemPromptStore(paths)
    expect(store.loadCustom()['Old']).toEqual({
      content: 'just a string',
      category: 'Custom',
      types: [],
      examples: []
    })
  })

  it('returns empty usage for a missing or malformed file', () => {
    const paths = makePaths(root)
    const store = new SystemPromptStore(paths)
    expect(store.loadUsage()).toEqual({ favorites: [], recent: [] })
    writeFileSync(paths.systemPromptUsageFile, 'not json', 'utf8')
    expect(store.loadUsage()).toEqual({ favorites: [], recent: [] })
  })

  it('caps the recent list at 30 entries on write', () => {
    const paths = makePaths(root)
    const store = new SystemPromptStore(paths)
    store.saveUsage({
      favorites: ['a'],
      recent: Array.from({ length: 45 }, (_, i) => `p${i}`)
    })
    expect(store.loadUsage().recent).toHaveLength(30)
    expect(store.loadUsage().recent[0]).toBe('p0')
  })
})

describe('parseAnalyzerJson', () => {
  it('strips a leading fence marker', () => {
    expect(parseAnalyzerJson('```json\n{"entities":[]}\n```')).toEqual({ entities: [] })
  })

  it('falls back to the outermost brace pair', () => {
    expect(parseAnalyzerJson('noise {"a":1} trailing')).toEqual({ a: 1 })
  })

  it('falls back to the outermost bracket pair for arrays', () => {
    expect(parseAnalyzerJson('[{"question":"q","options":[]}]')).toEqual([
      { question: 'q', options: [] }
    ])
  })

  it('throws with the raw output when nothing parses', () => {
    expect(() => parseAnalyzerJson('definitely not json')).toThrow(
      /Failed to parse prompt analyzer response as JSON/
    )
  })
})

describe('analyzer prompt construction', () => {
  it('switches the scene entity by mode', () => {
    expect(buildAnalyzePrompt('p', 'image', false)).toContain('an entity named "The Image"')
    expect(buildAnalyzePrompt('p', 'video', false)).toContain('an entity named "The Video"')
    expect(buildAnalyzePrompt('p', 'story', false)).toContain('an entity named "The Story"')
  })

  it('treats images as the source of truth when present', () => {
    expect(buildAnalyzePrompt('p', 'image', true)).toContain(
      'TREAT THE IMAGES AS THE SOURCE OF TRUTH'
    )
    expect(buildAnalyzePrompt('p', 'image', false)).toContain(
      'Analyze the text prompt to identify entities'
    )
  })

  it('asks exactly three clarifying questions and forbids aspect ratio', () => {
    const text = buildClarificationsPrompt('p', 'image', false, [])
    expect(text).toContain('Generate EXACTLY 3 questions')
    expect(text).toContain('NEVER ask about the aspect ratio or resolution')
  })

  it('lists previously asked questions so they are not repeated', () => {
    const text = buildClarificationsPrompt('p', 'image', false, ['What lighting?'])
    expect(text).toContain('- "What lighting?"')
  })
})

describe('sanitizeRefinedPrompt', () => {
  it('strips the common AI prefixes', () => {
    expect(sanitizeRefinedPrompt('Updated Prompt: a cat', 'x')).toBe('a cat')
    expect(sanitizeRefinedPrompt('Prompt: a cat', 'x')).toBe('a cat')
    expect(sanitizeRefinedPrompt('  Final prompt - a cat', 'x')).toBe('a cat')
  })

  it('leaves trailing bold markers behind, as the original does', () => {
    // DEFECT (reproduced, not fixed): the first replacement's `[:\s-]+` stops at
    // the `*`, and the follow-up `^\**Refined Prompt:\**` no longer matches
    // because the label is already gone. Dart yields the same string.
    expect(sanitizeRefinedPrompt('**Refined Prompt:** a cat', 'x')).toBe('** a cat')
  })

  it('leaves a clean prompt alone', () => {
    expect(sanitizeRefinedPrompt('a cat on a mat', 'x')).toBe('a cat on a mat')
  })

  it('falls back when the model returned nothing', () => {
    expect(sanitizeRefinedPrompt('', 'original')).toBe('original')
  })
})
