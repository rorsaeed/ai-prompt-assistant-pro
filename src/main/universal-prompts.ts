import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { app } from 'electron'
import type { UniversalPrompt, UniversalPromptData } from '@shared/models'
import { stripBom } from './strip-bom'

/**
 * Port of `loadUniversalPrompts`.
 * The bundled `resources/universal_prompts.json`, read with plain `fs`, so it lives in MAIN.
 */

function resourcePath(name: string): string {
  // Same resolution as SystemPromptStore: unpacked beside the asar when
  // packaged, at the repo root in dev.
  const resourcesRoot = process.resourcesPath
  if (typeof resourcesRoot === 'string' && resourcesRoot.length > 0) {
    const packaged = join(resourcesRoot, 'resources', name)
    if (existsSync(packaged)) return packaged
  }
  return join(app.getAppPath(), 'resources', name)
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null
}

function textOrNull(value: unknown): string | null {
  return typeof value === 'string' && value.trim().length > 0 ? value.trim() : null
}

/** A web address, or nothing: the page opens in the browser. */
function webUrlOrNull(value: unknown): string | null {
  const text = textOrNull(value)
  return text !== null && /^https?:\/\//i.test(text) ? text : null
}

/** `UniversalPrompt.fromJson`. */
function toPrompt(raw: Record<string, unknown>): UniversalPrompt {
  const rawImages = Array.isArray(raw['images']) ? (raw['images'] as unknown[]) : []
  return {
    title: typeof raw['title'] === 'string' ? raw['title'] : 'Untitled',
    description: typeof raw['description'] === 'string' ? raw['description'] : null,
    prompt: typeof raw['prompt'] === 'string' ? raw['prompt'] : '',
    // Badge images are filtered out at parse time, not at render time.
    images: rawImages
      .filter((url): url is string => typeof url === 'string')
      .filter((url) => !url.includes('img.shields.io')),
    originalCategory:
      typeof raw['original_category'] === 'string' ? raw['original_category'] : null,
    author: textOrNull(raw['author']),
    sourceUrl: webUrlOrNull(raw['source_url'])
  }
}

export class UniversalPromptStore {
  /**
   * The asset is read-only and cannot change while the app runs, so the parsed
   * form is held. `rootBundle` caches the decoded string for the same reason;
   * the only difference is that Flutter re-runs `json.decode` per call, which is
   * pure cost with no observable effect.
   */
  private cached: UniversalPromptData | null = null

  load(): UniversalPromptData {
    if (this.cached !== null) return this.cached

    const file = resourcePath('universal_prompts.json')
    const parsed: unknown = JSON.parse(stripBom(readFileSync(file, 'utf8')))
    const data = asRecord(parsed)
    // `data['metadata'] as Map<String, dynamic>` is an unchecked cast in the
    // original: a malformed asset throws there and the FutureBuilder falls back
    // to `_fallbackExamples`. Throwing here reproduces that.
    if (data === null) throw new Error('universal_prompts.json is not an object')
    const metadata = asRecord(data['metadata'])
    const groupsRaw = asRecord(data['groups'])
    if (metadata === null) throw new Error('universal_prompts.json has no metadata')
    if (groupsRaw === null) throw new Error('universal_prompts.json has no groups')

    const groups: Record<string, UniversalPrompt[]> = {}
    for (const [key, value] of Object.entries(groupsRaw)) {
      if (!Array.isArray(value)) throw new Error(`group "${key}" is not a list`)
      groups[key] = value
        .map(asRecord)
        .filter((entry): entry is Record<string, unknown> => entry !== null)
        .map(toPrompt)
    }

    this.cached = {
      title: typeof metadata['title'] === 'string' ? metadata['title'] : 'Universal Prompts',
      description: typeof metadata['description'] === 'string' ? metadata['description'] : '',
      totalPrompts:
        typeof metadata['total_prompts'] === 'number' ? metadata['total_prompts'] : 0,
      groups
    }
    return this.cached
  }
}
