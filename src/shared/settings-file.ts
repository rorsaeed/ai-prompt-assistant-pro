import { z } from 'zod'
import {
  LOCAL_ENHANCER_PROVIDER_ID,
  providerLabel,
  UNSLOTH_PROVIDER_ID,
  type AppConfig,
  type ProviderConfig
} from './config'
import { isLocalEnhancerOwnFileId } from './local-enhancer-own-files'
import { SETTINGS_SECTION_IDS, type SettingsSectionId } from './settings-sections'

/**
 * The settings file: what "Export settings…" writes and "Import settings…" reads.
 *
 * `{ format, version, app_version, exported_at, settings }`, where `settings` is the config with
 * everything excluded below taken out. Which keys travel is decided by one table per level of
 * the config, `SETTING_KEY_RULES` for the top-level keys and `PROVIDER_FIELD_RULES` for a
 * provider's fields. Both are typed over the schema's own keys, so a key added to `configSchema`
 * (or to `providerConfigSchema`) does not compile until it is classified, and
 * `tests/unit/settings-backup.test.ts` holds the runtime schema to the tables as well. A key the
 * tables do not name is never written to a file: export walks the tables, not the config.
 */

export const SETTINGS_FILE_FORMAT = 'ai-prompt-writer-settings'

/** The format version this build writes, and the newest it reads. A newer file is refused. */
export const SETTINGS_FILE_VERSION = 1

/** A settings file is a few kilobytes; anything past this is not one and is not read. */
export const SETTINGS_FILE_MAX_BYTES = 2 * 1024 * 1024

/**
 * Why a key never travels in a settings file:
 * - `secret`: an API key or anything key-like;
 * - `machine`: a path, a place or a choice that only means something on this computer;
 * - `state`: where the user was last, recorded as they work, not a setting;
 * - `marker`: a version marker.
 */
export const SETTINGS_EXCLUSION_REASONS = [
  'secret',
  'machine',
  'state',
  'marker'
] as const

export type SettingsExclusionReason = (typeof SETTINGS_EXCLUSION_REASONS)[number]

/** `export`: written to a settings file and taken from one. Otherwise why it never is. */
export type SettingsTransfer = 'export' | SettingsExclusionReason

export interface SettingKeyRule {
  /** The Settings page section the key belongs to: an import's preview counts by it. */
  readonly section: SettingsSectionId
  readonly transfer: SettingsTransfer
  /**
   * Restored to `defaultConfig`'s value by "Reset settings to defaults". The providers'
   * keys (`api_provider`, `visible_providers`, `custom_providers`, `providers`) are kept whole:
   * keys, addresses, models, each provider's options.
   */
  readonly reset: boolean
}

/** Every top-level key of `configSchema`, classified. */
export const SETTING_KEY_RULES: { readonly [K in keyof AppConfig]-?: SettingKeyRule } = {
  api_provider: { section: 'chat', transfer: 'export', reset: false },
  google_api_key: { section: 'providers', transfer: 'secret', reset: false },
  last_system_prompt_name: { section: 'chat', transfer: 'export', reset: true },
  theme_mode: { section: 'appearance', transfer: 'export', reset: true },
  theme_name: { section: 'appearance', transfer: 'export', reset: true },
  design_style: { section: 'appearance', transfer: 'export', reset: true },
  custom_accent_color: { section: 'appearance', transfer: 'export', reset: true },
  ui_zoom: { section: 'appearance', transfer: 'export', reset: true },

  startup_tab: { section: 'general', transfer: 'export', reset: true },
  last_tab_route: { section: 'general', transfer: 'state', reset: false },
  window_restore_bounds: { section: 'general', transfer: 'export', reset: true },
  window_bounds: { section: 'general', transfer: 'machine', reset: false },

  svg_studio_provider_override: { section: 'studios', transfer: 'export', reset: true },
  bulk_analysis_provider_override: { section: 'studios', transfer: 'export', reset: true },
  temp_auto_clean_days: { section: 'storage', transfer: 'export', reset: true },
  default_save_folder: { section: 'storage', transfer: 'machine', reset: true },
  notify_when_done: { section: 'notifications', transfer: 'export', reset: true },
  notify_sound: { section: 'notifications', transfer: 'export', reset: true },
  request_timeout_seconds: { section: 'advanced', transfer: 'export', reset: true },

  auto_system_prompt: { section: 'chat', transfer: 'export', reset: true },
  generation_output_type: { section: 'chat', transfer: 'export', reset: true },
  local_enhancer_last_setup_app_version: { section: 'providers', transfer: 'marker', reset: false },
  visible_providers: { section: 'providers', transfer: 'export', reset: false },
  custom_providers: { section: 'providers', transfer: 'export', reset: false },

  history_panel_visible: { section: 'appearance', transfer: 'export', reset: true },
  history_panel_width: { section: 'appearance', transfer: 'export', reset: true },
  settings_sidebar_collapsed: { section: 'appearance', transfer: 'export', reset: true },
  settings_sidebar_width: { section: 'appearance', transfer: 'export', reset: true },
  nav_pane_collapsed: { section: 'appearance', transfer: 'export', reset: true },
  expanded_settings_sections: { section: 'appearance', transfer: 'export', reset: true },
  history_density: { section: 'appearance', transfer: 'export', reset: true },
  history_view_mode: { section: 'appearance', transfer: 'export', reset: true },
  send_with_enter: { section: 'input', transfer: 'export', reset: true },
  providers: { section: 'providers', transfer: 'export', reset: false }
}

/**
 * Every field of a provider's entry, classified. Only the `export` fields of a provider are
 * written; on import they are merged into a provider this computer knows, and every other field
 * (its key, its program, where its weights are) stays this computer's.
 */
export const PROVIDER_FIELD_RULES: { readonly [K in keyof ProviderConfig]-?: SettingsTransfer } = {
  api_base_url: 'export',
  api_key: 'secret',
  selected_models: 'export',
  keep_alive: 'export',
  unload_after_response: 'export',
  local_enhancer_model_no: 'export',
  local_enhancer_backend: 'export',
  local_enhancer_auto_unload: 'export',
  local_enhancer_mode: 'export',
  local_enhancer_max_new_tokens: 'export',
  local_enhancer_video_fps: 'export',
  local_enhancer_temperature: 'export',
  local_enhancer_top_p: 'export',
  local_enhancer_seed: 'export',
  local_enhancer_thinking: 'export',
  /** The llama.cpp build installed on this computer. */
  llama_cpp_build: 'machine',
  /** The llama.cpp backend this computer's card takes. */
  llama_cpp_backend: 'machine',
  /** Folders of this computer that hold the user's own GGUF files, and whether LM Studio's is read. */
  local_enhancer_own_folders: 'machine',
  local_enhancer_lmstudio_files: 'machine',

  /** Where the Local Enhancer's multi-gigabyte weights are kept on this computer. */
  local_enhancer_storage_mode: 'machine',
  local_enhancer_custom_path: 'machine',
  free_route: 'export',
  google_thinking_level: 'export',
  google_search_grounding: 'export',
  google_safety_off: 'export',

  unsloth_server_tools: 'export'
}

/** The top-level keys, in the table's order. */
export function settingKeys(): (keyof AppConfig)[] {
  return Object.keys(SETTING_KEY_RULES) as (keyof AppConfig)[]
}

/** The provider fields a settings file carries. */
export function exportedProviderFields(): (keyof ProviderConfig)[] {
  return (Object.keys(PROVIDER_FIELD_RULES) as (keyof ProviderConfig)[]).filter(
    (field) => PROVIDER_FIELD_RULES[field] === 'export'
  )
}

/** The sections "Reset settings to defaults" changes, in page order. */
export function resetSettingsSections(): SettingsSectionId[] {
  const rules = Object.values(SETTING_KEY_RULES)
  return SETTINGS_SECTION_IDS.filter((id) => rules.some((rule) => rule.reset && rule.section === id))
}

/** A query parameter or a user-info part whose name says it carries a credential. */
const CREDENTIAL_NAME = /key|token|secret|pass|auth|sig|credential|session/iu

/**
 * Whether a base URL carries something key-like: a user name or password, or a query parameter
 * named like a credential. Such a URL is never exported and never imported. A string that is
 * not a URL at all is treated as one when it has an `@` or a query.
 */
export function isCredentialBearingUrl(raw: string): boolean {
  let url: URL
  try {
    url = new URL(raw.trim())
  } catch {
    return raw.includes('@') || raw.includes('?')
  }
  if (url.username !== '' || url.password !== '') return true
  for (const name of url.searchParams.keys()) {
    if (CREDENTIAL_NAME.test(name)) return true
  }
  return false
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** A provider's entry as a settings file carries it, or null when it has nothing to carry. */
export function exportableProvider(provider: ProviderConfig): Record<string, unknown> | null {
  const out: Record<string, unknown> = {}
  for (const field of exportedProviderFields()) {
    const value = provider[field]
    if (value === undefined) continue
    if (field === 'api_base_url' && typeof value === 'string' && isCredentialBearingUrl(value)) continue
    out[field] = structuredClone(value)
  }
  return Object.keys(out).length === 0 ? null : out
}

/**
 * Whether a provider's exported field holds a value bound to this computer: Built-in AI · Text's chosen
 * model when it is one of the user's own files (`own:<16 hex>`, a hash of a path here, never listed elsewhere). Such a
 * value is never written to a file, and one a file carries is never imported over this computer's choice.
 */
export function isMachineBoundProviderValue(id: string, field: keyof ProviderConfig, value: unknown): boolean {
  return (
    id === LOCAL_ENHANCER_PROVIDER_ID &&
    field === 'selected_models' &&
    Array.isArray(value) &&
    value.some((model) => typeof model === 'string' && isLocalEnhancerOwnFileId(model))
  )
}

/** Whether a provider and model name one of the user's own GGUF files, an id only this computer can read. */
function namesOwnFile(provider: unknown, model: unknown): boolean {
  // Trimmed as the keys' own schemas read a provider.
  if (typeof provider !== 'string' || provider.trim() !== LOCAL_ENHANCER_PROVIDER_ID) return false
  return typeof model === 'string' && isLocalEnhancerOwnFileId(model)
}

/** A top-level value parted into what any computer can use and what names a file of one computer. */
export interface MachineBoundParts {
  /** What a settings file may carry; undefined when nothing of the value may. */
  readonly travels: unknown
  /** What stays on the computer it was set on; undefined when nothing does. */
  readonly stays: unknown
}

/**
 * A top-level value held to the rule `isMachineBoundProviderValue` keeps for the chosen model. The
 * summary model and the studios' provider choices name one model, so the whole value stays; the agent's windows and
 * its *Use all tools* list hold one entry per model, so only the entries of the user's own files do. The other keys
 * hold no chat model of Built-in AI · Text.
 */
export function machineBoundParts(key: keyof AppConfig, value: unknown): MachineBoundParts {
  switch (key) {
    case 'svg_studio_provider_override':
    case 'bulk_analysis_provider_override':
      return isRecord(value) && namesOwnFile(value['provider'], value['model'])
        ? { travels: undefined, stays: value }
        : { travels: value, stays: undefined }
    default:
      return { travels: value, stays: undefined }
  }
}

/**
 * The config as a settings file carries it: every key the table marks `export`, and of each
 * provider only its `export` fields. Walks the tables, never the config, so nothing a table does
 * not name can leave.
 */
export function exportableSettings(config: AppConfig): Record<string, unknown> {
  const settings: Record<string, unknown> = {}
  for (const key of settingKeys()) {
    if (SETTING_KEY_RULES[key].transfer !== 'export') continue
    if (key === 'providers') {
      const providers: Record<string, unknown> = {}
      for (const [id, provider] of Object.entries(config.providers)) {
        const entry = exportableProvider(provider)
        if (entry !== null && isMachineBoundProviderValue(id, 'selected_models', entry['selected_models'])) {
          delete entry['selected_models']
        }
        if (entry !== null && Object.keys(entry).length > 0) providers[id] = entry
      }
      settings[key] = providers
      continue
    }
    // The id of one of the user's own files never leaves, whichever key holds it.
    const value = machineBoundParts(key, config[key]).travels
    if (value === undefined) continue
    // A local generator's address is a URL like a provider's base URL: one that carries a
    // credential (a token-protected ComfyUI's `?token=`) stays on this computer.
    settings[key] = structuredClone(value)
  }
  return settings
}

export const settingsFileSchema = z.object({
  format: z.literal(SETTINGS_FILE_FORMAT),
  version: z.number().int().positive(),
  app_version: z.string().max(64),
  exported_at: z.string().max(64),
  settings: z.record(z.string(), z.unknown())
})

export type SettingsFile = z.infer<typeof settingsFileSchema>

/** The file "Export settings…" writes. */
export function buildSettingsFile(config: AppConfig, appVersion: string, now: Date): SettingsFile {
  return {
    format: SETTINGS_FILE_FORMAT,
    version: SETTINGS_FILE_VERSION,
    app_version: appVersion,
    exported_at: now.toISOString(),
    settings: exportableSettings(config)
  }
}

/** Why a file cannot be imported. */
export const SETTINGS_IMPORT_REFUSALS = ['unreadable', 'too-large', 'not-settings', 'newer-version'] as const
export type SettingsImportRefusal = (typeof SETTINGS_IMPORT_REFUSALS)[number]

export type ParsedSettingsFile =
  | { readonly ok: true; readonly file: SettingsFile }
  | { readonly ok: false; readonly reason: SettingsImportRefusal }

/**
 * Reads a settings file's text. The format is checked first and the version next, so a file
 * from a newer build is refused as such even when its shape has changed.
 */
export function parseSettingsFile(text: string): ParsedSettingsFile {
  let raw: unknown
  try {
    raw = JSON.parse(text.charCodeAt(0) === 0xfeff ? text.slice(1) : text)
  } catch {
    return { ok: false, reason: 'unreadable' }
  }
  if (!isRecord(raw) || raw['format'] !== SETTINGS_FILE_FORMAT) return { ok: false, reason: 'not-settings' }
  const version = raw['version']
  if (typeof version === 'number' && Number.isInteger(version) && version > SETTINGS_FILE_VERSION) {
    return { ok: false, reason: 'newer-version' }
  }
  const parsed = settingsFileSchema.safeParse(raw)
  if (!parsed.success || parsed.data.version !== SETTINGS_FILE_VERSION) return { ok: false, reason: 'not-settings' }
  return { ok: true, file: parsed.data }
}

/**
 * Whether two config values are the same setting: JSON-deep, key order ignored, and `null`
 * the same as absent (both are "not set" in every nullish key).
 */
export function sameSettingValue(a: unknown, b: unknown): boolean {
  if (a === undefined || a === null) return b === undefined || b === null
  if (b === undefined || b === null) return false
  if (Array.isArray(a)) {
    return Array.isArray(b) && a.length === b.length && a.every((item, index) => sameSettingValue(item, b[index]))
  }
  if (isRecord(a)) {
    if (!isRecord(b)) return false
    const keys = new Set([...Object.keys(a), ...Object.keys(b)])
    for (const key of keys) {
      if (!sameSettingValue(a[key], b[key])) return false
    }
    return true
  }
  return Object.is(a, b)
}

/** One setting that differs between two configs. */
export interface SettingsDifference {
  readonly section: SettingsSectionId
  /** `theme_name`, `providers.Ollama.keep_alive`, `custom_providers.my-proxy`. */
  readonly path: string
}

function recordOf(value: unknown): Record<string, unknown> {
  return isRecord(value) ? value : {}
}

/**
 * Every setting that differs between two configs, each counted once: a top-level key, a
 * custom provider's entry, or one field of one provider.
 */
export function settingsDifferences(before: AppConfig, after: AppConfig): SettingsDifference[] {
  const out: SettingsDifference[] = []
  for (const key of settingKeys()) {
    const section = SETTING_KEY_RULES[key].section
    if (key === 'providers' || key === 'custom_providers') {
      const a = recordOf(before[key])
      const b = recordOf(after[key])
      for (const id of new Set([...Object.keys(a), ...Object.keys(b)])) {
        if (key === 'custom_providers') {
          if (!sameSettingValue(a[id], b[id])) out.push({ section, path: `${key}.${id}` })
          continue
        }
        const fieldsA = recordOf(a[id])
        const fieldsB = recordOf(b[id])
        for (const field of new Set([...Object.keys(fieldsA), ...Object.keys(fieldsB)])) {
          if (!sameSettingValue(fieldsA[field], fieldsB[field])) out.push({ section, path: `${key}.${id}.${field}` })
        }
      }
      continue
    }
    if (!sameSettingValue(before[key], after[key])) out.push({ section, path: key })
  }
  return out
}

/** How many settings of each section differ, in page order; sections with none left out. */
export function countBySection(
  differences: readonly SettingsDifference[]
): { section: SettingsSectionId; count: number }[] {
  return SETTINGS_SECTION_IDS.map((section) => ({
    section,
    count: differences.filter((difference) => difference.section === section).length
  })).filter((entry) => entry.count > 0)
}

/**
 * A change an import would make that the preview names one by one, not only counts: one that lowers a guard or sends data somewhere new. A key stored here is
 * never sent to a server the file names (`planSettingsImport`), but a provider that holds none may
 * be pointed at one, and a key given to it later goes there too.
 */
export const settingsImportWarningSchema = z.discriminatedUnion('kind', [
  /** A provider's requests would go to another server: its name, and that server's host. */
  z.object({ kind: z.literal('provider-address'), provider: z.string().max(200), host: z.string().max(260) }),
  /** Unsloth Studio's server-side tools switched on: its web search and code execution run with no card. */
  z.object({ kind: z.literal('unsloth-server-tools-on') }),
])

export type SettingsImportWarning = z.infer<typeof settingsImportWarningSchema>

/** The server an address reaches, as a person reads it: its host, or the address itself. */
function serverOf(address: string): string {
  const trimmed = address.trim()
  try {
    const host = new URL(trimmed).host
    if (host.length > 0) return host.slice(0, 260)
  } catch {
    // Not a URL: shown as written.
  }
  return trimmed.slice(0, 260)
}

/** Whether two addresses reach the same server; an empty one is the provider's own. */
function sameServer(a: string, b: string): boolean {
  try {
    return new URL(a.trim()).origin === new URL(b.trim()).origin
  } catch {
    return a.trim() === b.trim()
  }
}

/**
 * The changes from `before` to `after` an import's preview names: every provider pointed at
 * another server (by name, in name order), then the guards, in page order.
 */
export function settingsImportWarnings(before: AppConfig, after: AppConfig): SettingsImportWarning[] {
  const addresses: { provider: string; host: string }[] = []
  for (const [id, provider] of Object.entries(after.providers)) {
    const next = provider.api_base_url.trim()
    if (next.length === 0) continue
    const was = before.providers[id]?.api_base_url ?? ''
    if (was.trim().length > 0 && sameServer(was, next)) continue
    addresses.push({ provider: providerLabel(id, after.custom_providers).slice(0, 200), host: serverOf(next) })
  }
  addresses.sort((a, b) => a.provider.localeCompare(b.provider))
  const out: SettingsImportWarning[] = addresses.map((entry) => ({ kind: 'provider-address', ...entry }))
  if (
    before.providers[UNSLOTH_PROVIDER_ID]?.unsloth_server_tools !== true &&
    after.providers[UNSLOTH_PROVIDER_ID]?.unsloth_server_tools === true
  ) {
    out.push({ kind: 'unsloth-server-tools-on' })
  }
  return out
}
