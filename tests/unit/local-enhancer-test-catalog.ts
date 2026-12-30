import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import {
  parseLocalEnhancerCatalog,
  type LocalEnhancerCatalog
} from '@shared/local-enhancer-catalog'
import { localEnhancerModelBook, type LocalEnhancerModelBook } from '@shared/local-enhancer-models'
import { LOCAL_ENHANCER_ASSET_CATALOG, type LocalEnhancerModelId, type ModelAssetSpec } from '@shared/local-enhancer'

/**
 * catalogues for Built-in AI · Text's tests, made from the bundled copy so they are always catalogues
 * the app reads (every one is parsed again by `parseLocalEnhancerCatalog`):
 * - the bundled copy as it ships (`bundledLocalEnhancerCatalog`);
 * - with one entry's files re-pinned to bytes the test serves (`repinnedLocalEnhancerCatalog`), their sizes and
 *   sha256 computed, `totalBytes` summed again;
 * - with entries only the tests know added (`TEST_LANTERN_ENTRY`), never one of the seven.
 */

/** From the repository's root, where vitest runs: `import.meta.url` is no file address in the component project. */
export const BUNDLED_LOCAL_ENHANCER_CATALOG_PATH = join(process.cwd(), 'resources', 'local-enhancer', 'catalog.json')

type JsonEntry = Record<string, unknown> & { id: string; files: Record<string, unknown>[] }
type JsonCatalog = { schema: number; revision: number; entries: JsonEntry[] }

export function bundledLocalEnhancerCatalogJson(): JsonCatalog {
  return JSON.parse(readFileSync(BUNDLED_LOCAL_ENHANCER_CATALOG_PATH, 'utf8')) as JsonCatalog
}

function parsed(json: JsonCatalog): LocalEnhancerCatalog {
  const text = JSON.stringify(json)
  const catalog = parseLocalEnhancerCatalog(text)
  if (catalog === null) throw new Error(`not a catalogue the app reads: ${text.slice(0, 200)}`)
  return catalog
}

export function bundledLocalEnhancerCatalog(): LocalEnhancerCatalog {
  return parsed(bundledLocalEnhancerCatalogJson())
}

export function sha256Hex(body: Buffer): string {
  return createHash('sha256').update(body).digest('hex')
}

/** What one file is re-pinned to: the bytes a test serves, and where it serves them (the entry's own when left out). */
export interface TestPin {
  readonly body: Buffer
  readonly repository?: string
  readonly revision?: string
  readonly path?: string
}

/**
 * The bundled catalogue (plus `extra` entries) with the files of entry `id` re-pinned: `pin(name)` answers a file's
 * new bytes (and optionally its place), or null to leave it as it is.
 */
export function repinnedLocalEnhancerCatalog(
  id: string,
  pin: (name: string) => TestPin | null,
  extra: readonly JsonEntry[] = []
): LocalEnhancerCatalog {
  const json = bundledLocalEnhancerCatalogJson()
  json.entries.push(...extra.map((entry) => structuredClone(entry)))
  const entry = json.entries.find((one) => one.id === id)
  if (entry === undefined) throw new Error(`${id} is not in the test catalogue`)
  for (const file of entry.files) {
    const next = pin(String(file['name']))
    if (next === null) continue
    file['size'] = next.body.length
    file['sha256'] = sha256Hex(next.body)
    if (next.repository !== undefined) file['repository'] = next.repository
    if (next.revision !== undefined) file['revision'] = next.revision
    if (next.path !== undefined) file['path'] = next.path
  }
  entry['totalBytes'] = entry.files.reduce((sum, file) => sum + Number(file['size']), 0)
  return parsed(json)
}

/** The bundled catalogue with entries only the tests know added after it. */
export function localEnhancerCatalogWith(...extra: readonly JsonEntry[]): LocalEnhancerCatalog {
  const json = bundledLocalEnhancerCatalogJson()
  json.entries.push(...extra.map((entry) => structuredClone(entry)))
  return parsed(json)
}

export function bookOf(catalog: LocalEnhancerCatalog): LocalEnhancerModelBook {
  return localEnhancerModelBook(catalog)
}

export const TEST_LANTERN_REVISION = '1234567890abcdef1234567890abcdef12345678'
export const TEST_LANTERN_REPOSITORY = 'apa-test/lantern-9b-GGUF'

/**
 * A model no build ever shipped, with facts none of the seven has, so a reader that answers from Gemma 4 E4B (the
 * default) or from nothing is caught: text only (no projector), thinks with no switch, a 49,152-token context.
 */
export const TEST_LANTERN_ENTRY: JsonEntry = {
  id: 'test_lantern_9b',
  name: 'Test Lantern 9B',
  description: 'A model only the tests know: text in, text out.',
  status: 'current',
  downloadable: true,
  folder: 'Test_Lantern_9B',
  files: [
    {
      role: 'model',
      repository: TEST_LANTERN_REPOSITORY,
      revision: TEST_LANTERN_REVISION,
      path: 'lantern-9b-Q4_K_M.gguf',
      name: 'lantern-9b-Q4_K_M.gguf',
      size: 5000,
      sha256: 'a'.repeat(64)
    },
    {
      role: 'chat_template',
      repository: TEST_LANTERN_REPOSITORY,
      revision: TEST_LANTERN_REVISION,
      path: 'templates/chat_template.jinja',
      name: 'chat_template.jinja',
      size: 300,
      sha256: 'b'.repeat(64)
    }
  ],
  totalBytes: 5300,
  contextLength: 49152,
  minBuild: 'b12921',
  memoryGb: 7.5,
  tested: false,
  capabilities: {
    images: false,
    videoFrames: false,
    audio: false,
    thinks: true,
    thinkingSwitch: false,
    reasoningEfforts: []
  }
}

/** The files the app's own table lists for one of the seven models. */
export function getLocalEnhancerAssets(modelId: string): readonly ModelAssetSpec[] {
  return LOCAL_ENHANCER_ASSET_CATALOG[modelId as LocalEnhancerModelId]
}
