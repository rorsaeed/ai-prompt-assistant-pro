import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { app } from 'electron'
import type {
  SystemPromptRecord,
  SystemPromptUsage
} from '@shared/models'
import type { AppPaths } from './paths'
import { stripBom } from './strip-bom'

/**
 * Port of the system-prompt half of StorageService.
 *
 * `system_prompts.json` and `system_prompt_usage.json` are separate files on
 * purpose — a corrupt usage write can never take the API keys in `config.json`
 * with it.
 */

/** Maximum number of recently used system prompts kept on disk. */
export const MAX_RECENT_SYSTEM_PROMPTS = 30

export type PredefinedPrompts = Record<string, Record<string, SystemPromptRecord>>

function resourcePath(name: string): string {
  // In dev, resources/ sits at the repo root; when packaged it is unpacked
  // beside the asar (electron-builder.yml `asarUnpack`). `process.resourcesPath`
  // only exists inside Electron, so unit tests fall through to the app path.
  const resourcesRoot = process.resourcesPath
  if (typeof resourcesRoot === 'string' && resourcesRoot.length > 0) {
    const packaged = join(resourcesRoot, 'resources', name)
    if (existsSync(packaged)) return packaged
  }
  return join(app.getAppPath(), 'resources', name)
}

export class SystemPromptStore {
  constructor(private readonly paths: AppPaths) {}

  /**
   * `StorageService.loadPredefinedPrompts`.
   * Tolerates the legacy plain-string form.
   */
  loadPredefined(): PredefinedPrompts {
    const file = resourcePath('predefined_prompts.json')
    if (!existsSync(file)) return {}
    let raw: unknown
    try {
      raw = JSON.parse(stripBom(readFileSync(file, 'utf8')))
    } catch {
      return {}
    }
    if (typeof raw !== 'object' || raw === null) return {}

    const result: PredefinedPrompts = {}
    for (const [category, prompts] of Object.entries(raw as Record<string, unknown>)) {
      if (typeof prompts !== 'object' || prompts === null) continue
      const parsed: Record<string, SystemPromptRecord> = {}
      for (const [name, value] of Object.entries(prompts as Record<string, unknown>)) {
        if (typeof value === 'string') {
          // Legacy plain-string format.
          parsed[name] = { content: value, category, types: [], examples: [] }
        } else if (typeof value === 'object' && value !== null) {
          const record = value as Record<string, unknown>
          parsed[name] = {
            content: typeof record['content'] === 'string' ? record['content'] : '',
            category,
            types: stringList(record['types']),
            examples: stringList(record['examples'])
          }
        }
      }
      result[category] = parsed
    }
    return result
  }

  /**
   * `StorageService.loadSystemPrompts`, including
   * the migration from the old flat `name -> content` shape.
   */
  loadCustom(): Record<string, SystemPromptRecord> {
    if (!existsSync(this.paths.systemPromptsFile)) return {}
    let raw: unknown
    try {
      raw = JSON.parse(stripBom(readFileSync(this.paths.systemPromptsFile, 'utf8')))
    } catch {
      return {}
    }
    if (typeof raw !== 'object' || raw === null) return {}

    const result: Record<string, SystemPromptRecord> = {}
    for (const [name, value] of Object.entries(raw as Record<string, unknown>)) {
      if (typeof value === 'string') {
        result[name] = { content: value, category: 'Custom', types: [], examples: [] }
      } else if (typeof value === 'object' && value !== null) {
        const record = value as Record<string, unknown>
        result[name] = {
          content: typeof record['content'] === 'string' ? record['content'] : '',
          category: typeof record['category'] === 'string' ? record['category'] : 'Custom',
          types: stringList(record['types']),
          examples: stringList(record['examples'])
        }
      }
    }
    return result
  }

  saveCustom(name: string, record: SystemPromptRecord): void {
    const prompts = this.loadCustom()
    prompts[name] = record
    this.writeCustom(prompts)
  }

  deleteCustom(name: string): void {
    const prompts = this.loadCustom()
    delete prompts[name]
    this.writeCustom(prompts)
  }

  private writeCustom(prompts: Record<string, SystemPromptRecord>): void {
    writeFileSync(this.paths.systemPromptsFile, JSON.stringify(prompts, null, 2), 'utf8')
  }

  /**
   * `StorageService.loadSystemPromptUsage`.
   * A missing or malformed file yields empty collections.
   */
  loadUsage(): SystemPromptUsage {
    if (!existsSync(this.paths.systemPromptUsageFile)) {
      return { favorites: [], recent: [] }
    }
    try {
      const raw: unknown = JSON.parse(
        stripBom(readFileSync(this.paths.systemPromptUsageFile, 'utf8'))
      )
      if (typeof raw !== 'object' || raw === null) return { favorites: [], recent: [] }
      const record = raw as Record<string, unknown>
      return {
        favorites: stringList(record['favorites']),
        recent: stringList(record['recent'])
      }
    } catch {
      return { favorites: [], recent: [] }
    }
  }

  saveUsage(usage: SystemPromptUsage): void {
    const trimmed =
      usage.recent.length > MAX_RECENT_SYSTEM_PROMPTS
        ? usage.recent.slice(0, MAX_RECENT_SYSTEM_PROMPTS)
        : usage.recent
    writeFileSync(
      this.paths.systemPromptUsageFile,
      JSON.stringify({ version: 1, favorites: usage.favorites, recent: trimmed }, null, 2),
      'utf8'
    )
  }
}

function stringList(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value.filter((v): v is string => typeof v === 'string')
}
