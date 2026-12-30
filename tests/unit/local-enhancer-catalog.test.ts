import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import {
  LOCAL_ENHANCER_ASSET_CATALOG,
  LOCAL_ENHANCER_MODEL_IDS,
  LOCAL_ENHANCER_MODELS,
  LOCAL_ENHANCER_RUNTIME_SPECS
} from '@shared/local-enhancer'
import {
  LOCAL_ENHANCER_CATALOG_MAX_BYTES,
  expectedLegacyFacts,
  localEnhancerCatalogFileOf,
  localEnhancerLegacyProblems,
  parseLocalEnhancerCatalog,
  type LocalEnhancerCatalog
} from '@shared/local-enhancer-catalog'
import { LocalEnhancerCatalogReader } from '../../src/main/local-enhancer-catalog'

/**
 * Built-in AI · Text's model catalogue. The bundled copy parses, names no address and holds the seven
 * exactly as `src/shared/local-enhancer.ts` does; the approved entries are all there. The format refuses, whole, an
 * address, another schema, a bad pin, a duplicate id or folder, a body past the limit, a broken file rule and any copy
 * that drops or alters one of the seven. The reader uses the bundled copy unless a published one parses with a higher
 * revision, reads at most once a day (a failed read or a 404 spends the day), and follows the one isolation policy.
 */

const BUNDLED_PATH = join(process.cwd(), 'resources', 'local-enhancer', 'catalog.json')
const BUNDLED_TEXT = readFileSync(BUNDLED_PATH, 'utf8')
const BUNDLED = JSON.parse(BUNDLED_TEXT) as LocalEnhancerCatalog

/** the measured § Proposed catalogue. */
const APPROVED_NEW = [
  'gemma4_e2b_qat',
  'gemma4_e4b_qat',
  'ministral3_8b',
  'gemma4_e4b_uncensored_aggressive',
  'gemma4_12b_qat',
  'ministral3_14b',
  'gpt_oss_20b',
  'qwen38_27b',
  'gemma4_26b_a4b_qat',
  'gemma4_31b_qat',
  'supergemma4_26b_uncensored'
]

const copy = (): LocalEnhancerCatalog => JSON.parse(BUNDLED_TEXT) as LocalEnhancerCatalog
const text = (catalog: unknown): string => JSON.stringify(catalog)
type Loose = Record<string, unknown>
const entryOf = (catalog: LocalEnhancerCatalog, id: string): Loose =>
  catalog.entries.find((entry) => entry.id === id) as unknown as Loose
const filesOf = (catalog: LocalEnhancerCatalog, id: string): Loose[] => entryOf(catalog, id)['files'] as Loose[]

describe('the bundled catalogue', () => {
  it('parses at revision 1: the seven and every approved new entry, each file pinned, sized and hashed', () => {
    const catalog = parseLocalEnhancerCatalog(BUNDLED_TEXT)
    expect(catalog).not.toBeNull()
    expect(catalog?.revision).toBe(1)
    expect(catalog?.entries.map((entry) => entry.id)).toEqual([...LOCAL_ENHANCER_MODEL_IDS, ...APPROVED_NEW])
    for (const entry of catalog?.entries ?? []) {
      expect(entry.downloadable, entry.id).toBe(true)
      for (const file of entry.files) {
        expect(file.revision, `${entry.id} ${file.name}`).toMatch(/^[0-9a-f]{40}$/u)
        expect(file.sha256).toMatch(/^[0-9a-f]{64}$/u)
      }
    }
  })

  it('names no address anywhere', () => {
    expect(BUNDLED_TEXT).not.toMatch(/https?:/u)
    expect(BUNDLED_TEXT).not.toContain('://')
  })

  it('holds the seven exactly as src/shared/local-enhancer.ts does: ids, labels, folders, file names and launch facts', () => {
    const catalog = parseLocalEnhancerCatalog(BUNDLED_TEXT)
    expect(catalog).not.toBeNull()
    if (catalog === null) return
    expect(localEnhancerLegacyProblems(catalog.entries)).toEqual([])
    for (const [index, id] of LOCAL_ENHANCER_MODEL_IDS.entries()) {
      const entry = catalog.entries.find((one) => one.id === id)
      const model = LOCAL_ENHANCER_MODELS.find((one) => one.id === id)
      const runtime = LOCAL_ENHANCER_RUNTIME_SPECS[id]
      expect(entry?.legacy?.index, id).toBe(index)
      expect(entry?.name).toBe(model?.label)
      expect(entry?.folder).toBe(runtime.assetsFolder)
      expect(entry?.legacy?.displayName).toBe(runtime.displayName)
      expect(entry?.legacy?.variant).toBe(runtime.variant)
      expect(entry?.contextLength).toBe(model?.contextLength)
      expect(entry?.capabilities).toMatchObject({
        images: model?.supportsImage,
        videoFrames: model?.supportsVideo,
        thinks: model?.supportsThinking,
        thinkingSwitch: model?.supportsThinkingToggle
      })
      expect(entry === undefined ? null : localEnhancerCatalogFileOf(entry, 'model')?.name).toBe(runtime.modelFile)
      expect(entry === undefined ? null : (localEnhancerCatalogFileOf(entry, 'mmproj')?.name ?? null)).toBe(runtime.mmprojFile)
      expect(entry === undefined ? null : (localEnhancerCatalogFileOf(entry, 'chat_template')?.name ?? null)).toBe(runtime.chatTemplateFile)
      // Every file the app downloads today, under the same name, in the same folder; and from the same repository.
      const today = LOCAL_ENHANCER_ASSET_CATALOG[id].flatMap((asset) => asset.files.map((name) => `${asset.repoId}/${name}`))
      expect(entry?.files.map((file) => `${file.repository}/${file.name}`).sort()).toEqual([...today].sort())
    }
  })

  it('pins the seven as recorded (seven-pins.json), the 9B before its projector was renamed', () => {
    const pins = JSON.parse(readFileSync(join(process.cwd(), 'tests', 'fixtures', 'local-enhancer', 'seven-pins.json'), 'utf8')) as {
      models: { id: string; files: { repo: string; revision: string; path: string; size: number; sha256: string }[] }[]
    }
    for (const model of pins.models) {
      const files = BUNDLED.entries.find((entry) => entry.id === model.id)?.files ?? []
      expect(files.map((file) => [file.repository, file.revision, file.path, file.size, file.sha256])).toEqual(
        model.files.map((file) => [file.repo, file.revision, file.path, file.size, file.sha256])
      )
    }
    expect(BUNDLED.entries.find((entry) => entry.id === 'qwen35_9b_abliterated')?.files[0]?.revision).toBe(
      '84160f7e65a002017f27116638b793cda3849b48'
    )
  })

  it('marks JoyCaption older, and gives the measured memory only where it was measured', () => {
    expect(BUNDLED.entries.filter((entry) => entry.status === 'older').map((entry) => entry.id)).toEqual(['llama_joycaption_beta_one'])
    for (const entry of BUNDLED.entries) {
      if (!entry.tested) expect(entry.memoryGb, entry.id).toBeNull()
    }
    expect(BUNDLED.entries.find((entry) => entry.id === 'qwen38_27b')?.capabilities.reasoningEfforts).toEqual(['low', 'medium', 'xhigh'])
    expect(BUNDLED.entries.find((entry) => entry.id === 'gpt_oss_20b')?.capabilities).toMatchObject({ thinks: true, thinkingSwitch: false })
  })
})

describe('the format', () => {
  const refuses: Record<string, (catalog: LocalEnhancerCatalog) => unknown> = {
    'an address in a description': (catalog) => {
      entryOf(catalog, 'gemma4_12b_qat')['description'] = 'See https://example.com'
    },
    'an address as a key': (catalog) => {
      ;(catalog as unknown as Loose)['https://x'] = 1
    },
    'another schema': (catalog) => {
      ;(catalog as unknown as Loose)['schema'] = 2
    },
    'a revision of 0': (catalog) => {
      ;(catalog as unknown as Loose)['revision'] = 0
    },
    'a branch for a file revision': (catalog) => {
      ;(filesOf(catalog, 'gemma4_12b_qat')[0] as Loose)['revision'] = 'main'
    },
    'an upper-case sha256': (catalog) => {
      const file = filesOf(catalog, 'gemma4_12b_qat')[0] as Loose
      file['sha256'] = String(file['sha256']).toUpperCase()
    },
    'a short sha256': (catalog) => {
      ;(filesOf(catalog, 'gemma4_12b_qat')[0] as Loose)['sha256'] = 'abc'
    },
    'a duplicate id': (catalog) => {
      catalog.entries.push({ ...(entryOf(catalog, 'gemma4_12b_qat') as unknown as LocalEnhancerCatalog['entries'][number]), folder: 'Other' })
    },
    'a folder two entries share, in another case': (catalog) => {
      entryOf(catalog, 'gemma4_12b_qat')['folder'] = 'gemma4_e2b_qat'
    },
    'the folder kept for the user’s own files, in another case': (catalog) => {
      entryOf(catalog, 'gemma4_12b_qat')['folder'] = 'Your_GGUF_Files'
    },
    'an id with a colon': (catalog) => {
      entryOf(catalog, 'gemma4_12b_qat')['id'] = 'own:0123456789abcdef'
    },
    'a climbing path': (catalog) => {
      ;(filesOf(catalog, 'gemma4_12b_qat')[0] as Loose)['path'] = '../weights.gguf'
    },
    'a model file that is not a .gguf': (catalog) => {
      ;(filesOf(catalog, 'gemma4_12b_qat')[0] as Loose)['name'] = 'weights.exe'
    },
    'two model files': (catalog) => {
      ;(filesOf(catalog, 'gemma4_12b_qat')[1] as Loose)['role'] = 'model'
    },
    'pictures with no projector': (catalog) => {
      const entry = entryOf(catalog, 'gemma4_12b_qat')
      const files = entry['files'] as Loose[]
      entry['files'] = files.slice(0, 1)
      entry['totalBytes'] = files[0]?.['size']
    },
    'video frames with no pictures': (catalog) => {
      ;(entryOf(catalog, 'gpt_oss_20b')['capabilities'] as Loose)['videoFrames'] = true
    },
    'a wrong total': (catalog) => {
      const entry = entryOf(catalog, 'gemma4_12b_qat')
      entry['totalBytes'] = Number(entry['totalBytes']) + 1
    },
    'a new entry marked not downloadable': (catalog) => {
      entryOf(catalog, 'gemma4_12b_qat')['downloadable'] = false
    },
    'a new entry with a legacy block': (catalog) => {
      entryOf(catalog, 'gemma4_12b_qat')['legacy'] = { index: 3, displayName: 'X', variant: 'x' }
    },
    'one of the seven dropped': (catalog) => {
      catalog.entries = catalog.entries.filter((entry) => entry.id !== 'gemma4_e4b')
    },
    'one of the seven relabelled': (catalog) => {
      entryOf(catalog, 'gemma4_e4b')['name'] = 'Gemma 4 E4B (new)'
    },
    'one of the seven in another folder': (catalog) => {
      entryOf(catalog, 'qwen35_4b_abliterated')['folder'] = 'Qwen3_5_4B'
    },
    'one of the seven with a renamed file': (catalog) => {
      ;(filesOf(catalog, 'qwen35_9b_abliterated')[1] as Loose)['name'] = 'mmproj-Qwen3.5-9B-BF16.gguf'
    },
    'one of the seven with another context': (catalog) => {
      entryOf(catalog, 'gemma4_e4b')['contextLength'] = 32768
    },
    'one of the seven with another thinking switch': (catalog) => {
      ;(entryOf(catalog, 'qwen35_4b_abliterated')['capabilities'] as Loose)['thinkingSwitch'] = false
    },
    'one of the seven out of its place': (catalog) => {
      ;(entryOf(catalog, 'gemma4_e4b')['legacy'] as Loose)['index'] = 6
    }
  }

  for (const [name, mutate] of Object.entries(refuses)) {
    it(`refuses the whole file for ${name}`, () => {
      const catalog = copy()
      mutate(catalog)
      expect(parseLocalEnhancerCatalog(text(catalog))).toBeNull()
    })
  }

  it('refuses a body past the limit, and text that is not JSON', () => {
    expect(parseLocalEnhancerCatalog(BUNDLED_TEXT + ' '.repeat(LOCAL_ENHANCER_CATALOG_MAX_BYTES))).toBeNull()
    expect(parseLocalEnhancerCatalog('{"schema":1')).toBeNull()
  })

  it('keeps unknown keys out of the way, so an older build reads a newer file', () => {
    const catalog = copy()
    entryOf(catalog, 'gemma4_12b_qat')['tags'] = ['new']
    ;(catalog as unknown as Loose)['notes'] = 'added later'
    const parsed = parseLocalEnhancerCatalog(text(catalog))
    expect(parsed).not.toBeNull()
    expect(entryOf(parsed as LocalEnhancerCatalog, 'gemma4_12b_qat')['tags']).toBeUndefined()
  })

  it('lets one of the seven be re-pinned, re-described or marked not downloadable', () => {
    const catalog = copy()
    const entry = entryOf(catalog, 'qwen35_9b_abliterated')
    entry['downloadable'] = false
    entry['description'] = 'Its repository has gone.'
    ;(filesOf(catalog, 'qwen35_9b_abliterated')[1] as Loose)['path'] = 'mmproj-Qwen3.5-9B-BF16.gguf'
    ;(filesOf(catalog, 'qwen35_9b_abliterated')[1] as Loose)['revision'] = 'f'.repeat(40)
    const parsed = parseLocalEnhancerCatalog(text(catalog))
    expect(parsed?.entries.find((one) => one.id === 'qwen35_9b_abliterated')?.downloadable).toBe(false)
  })

  it('reads an absent downloadable as true', () => {
    const catalog = copy()
    delete entryOf(catalog, 'gemma4_12b_qat')['downloadable']
    expect(parseLocalEnhancerCatalog(text(catalog))?.entries.find((one) => one.id === 'gemma4_12b_qat')?.downloadable).toBe(true)
  })

  it('derives the seven’s facts from the app’s own tables, in their order', () => {
    expect(LOCAL_ENHANCER_MODEL_IDS.map((id) => expectedLegacyFacts(id).index)).toEqual([0, 1, 2, 3, 4, 5, 6])
    expect(expectedLegacyFacts('gemma4_e4b').files).toHaveLength(8)
  })
})

// ── The reader ─────────────────────────────────────────────

let scratch: string

beforeEach(() => {
  scratch = mkdtempSync(join(tmpdir(), 'apa-llama-catalog-'))
})

afterEach(() => {
  rmSync(scratch, { recursive: true, force: true })
})

describe('the reader', () => {
  it('a bundled copy that cannot be read leaves no catalogue rather than an empty one', async () => {
    expect(await new LocalEnhancerCatalogReader({ bundledPath: join(scratch, 'missing.json') }).current()).toBeNull()
  })
})
