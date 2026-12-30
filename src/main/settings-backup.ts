import { randomUUID } from 'node:crypto'
import { readFile, stat } from 'node:fs/promises'
import { basename } from 'node:path'
import { z } from 'zod'
import { systemClock } from '@shared/clock'
import {

  configSchema,
  customProviderEntrySchema,
  defaultConfig,
  providerConfigSchema,
  providerLabel,
  providerUniverse,
  resolveFreeRoute,
  visibleProviderIds,
  type AppConfig,
  type ProviderConfig, } from '@shared/config'
import { customProviderNameProblem } from '@shared/custom-providers'
import { configPatchSchema, settingsImportAppearanceSchema, type SettingsImportAppearance } from '@shared/ipc'
import {
  PROVIDER_FIELD_RULES,
  SETTINGS_FILE_MAX_BYTES,
  SETTING_KEY_RULES,
  buildSettingsFile,
  isCredentialBearingUrl,
  isMachineBoundProviderValue,
  machineBoundParts,
  parseSettingsFile,
  sameSettingValue,
  settingKeys,
  settingsDifferences,
  settingsImportWarnings,
  type SettingsDifference,
  type SettingsImportRefusal,
  type SettingsImportWarning
} from '@shared/settings-file'
import { writeFileAtomically } from './atomic-write'
import type { ConfigStore } from './config-store'

/**
 * Settings export, import and reset. The file format and which keys travel are
 * `src/shared/settings-file.ts`; this is MAIN's side: building an import from a file against
 * the live config, building a reset, and the service the `storage` domain calls once MAIN's own
 * dialogs have produced a path.
 *
 * An import never takes a value on trust: each top-level value must pass `configSchema`'s own
 * rule for its key without the rule's fallback (a value the schema would have replaced by its
 * default is ignored, not imported as that default), and the config patch's rule for the same
 * key where there is one, so a file is held to exactly what the app's own controls are. A value
 * that fails is left as it is and counted as ignored.
 */

/** What an import would do to the live config. */
export interface SettingsImportPlan {
  readonly next: AppConfig
  readonly differences: readonly SettingsDifference[]
  /** Providers the file configures that this computer does not have, by their names. */
  readonly skippedProviders: readonly string[]
  /** The values the file holds that this version does not accept, by their paths. */
  readonly ignored: readonly string[]
  /** The changes the preview names one by one (`settingsImportWarnings`). */
  readonly warnings: readonly SettingsImportWarning[]
}

/** The appearance keys the theme transition carries (`patchAppearance`). */
const APPEARANCE_KEYS = ['design_style', 'theme_mode', 'theme_name', 'custom_accent_color'] as const

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function own(record: Record<string, unknown>, key: string): boolean {
  return Object.hasOwn(record, key)
}

/** A schema with its `.catch` fallback taken off, so a bad value fails instead of becoming the default. */
function withoutFallback(schema: z.ZodTypeAny): z.ZodTypeAny {
  if (!(schema instanceof z.ZodCatch)) return schema
  const inner: z.ZodTypeAny = (schema as z.ZodCatch<z.ZodTypeAny>).removeCatch()
  return withoutFallback(inner)
}

const TOP_LEVEL_SCHEMAS: Readonly<Record<string, z.ZodTypeAny>> = configSchema.shape
const PATCH_SCHEMAS: Readonly<Record<string, z.ZodTypeAny>> = configPatchSchema.shape
const PROVIDER_SCHEMAS: Readonly<Record<string, z.ZodTypeAny>> = providerConfigSchema.shape

/** The value as `configSchema` and the config patch both accept it, or undefined. */
function acceptedTopLevel(key: keyof AppConfig, value: unknown): { value: unknown } | undefined {
  const schema = TOP_LEVEL_SCHEMAS[key]
  if (schema === undefined) return undefined
  const parsed = withoutFallback(schema).safeParse(value)
  if (!parsed.success) return undefined
  const patchRule = PATCH_SCHEMAS[key]
  if (patchRule !== undefined && !patchRule.safeParse(value).success) return undefined
  return { value: parsed.data }
}

function setKey<K extends keyof AppConfig>(config: AppConfig, key: K, value: unknown): void {
  config[key] = value as AppConfig[K]
}

function setField<K extends keyof ProviderConfig>(provider: ProviderConfig, field: K, value: unknown): void {
  provider[field] = value as ProviderConfig[K]
}

/** The label a skipped provider is listed by: its name in the file, else the app's name for it. */
function skippedLabel(id: string, fileCustom: Record<string, unknown>): string {
  const entry = fileCustom[id]
  if (isRecord(entry) && typeof entry['display_name'] === 'string' && entry['display_name'].trim().length > 0) {
    return entry['display_name'].trim()
  }
  return providerLabel(id)
}

/**
 * Builds what importing `settings` (a parsed file's `settings`) would make of `current`. Pure:
 * `current` is not touched. `normalize` is the store's load-time repair.
 */
export function planSettingsImport(
  current: AppConfig,
  settings: Record<string, unknown>,
  normalize: (config: AppConfig) => AppConfig
): SettingsImportPlan {
  const next = structuredClone(current)
  const ignored: string[] = []
  const skipped = new Set<string>()
  const customHere = Object.keys(current.custom_providers ?? {})
  const known = new Set(providerUniverse(customHere))
  const fileCustom = own(settings, 'custom_providers') && isRecord(settings['custom_providers'])
    ? settings['custom_providers']
    : {}

  for (const key of settingKeys()) {
    if (SETTING_KEY_RULES[key].transfer !== 'export' || !own(settings, key)) continue
    // Another computer's own files are never taken, whichever key names them.
    const parts = machineBoundParts(key, settings[key])
    if (parts.stays !== undefined) ignored.push(key)
    if (parts.travels === undefined) continue
    const value = parts.travels
    switch (key) {
      case 'providers':
        importProviders(current, next, value, known, fileCustom, skipped, ignored)
        break
      case 'custom_providers':
        importCustomProviders(next, value, skipped, ignored)
        break
      case 'visible_providers':
        importVisibleProviders(current, next, value, known, fileCustom, settings['providers'], ignored)
        break
      case 'api_provider':
        if (typeof value === 'string' && known.has(value)) next.api_provider = value
        else ignored.push(key)
        break
      default: {
        const accepted = acceptedTopLevel(key, value)
        if (accepted === undefined) ignored.push(key)
        else setKey(next, key, accepted.value)
      }
    }
  }

  // As the patch does: the current provider must be one that is shown.
  const visible = visibleProviderIds(next.visible_providers, Object.keys(next.custom_providers ?? {}))
  if (!visible.includes(next.api_provider)) next.api_provider = visible[0] ?? current.api_provider

  const normalized = normalize(next)
  return {
    next: normalized,
    differences: settingsDifferences(current, normalized),
    skippedProviders: [...skipped],
    ignored,
    warnings: settingsImportWarnings(current, normalized)
  }
}

/** Whether a request of `id`'s carries a key stored on this computer. */
function holdsKeyHere(config: AppConfig, id: string): boolean {
  const key = config.providers[id]?.api_key
  if (typeof key === 'string' && key.length > 0) return true
  const legacy = config.google_api_key
  return (id === 'Google' || id === 'Vertex AI') && typeof legacy === 'string' && legacy.length > 0
}

/** Whether two base URLs reach the same server (scheme, host and port). */
function sameOrigin(a: string, b: string): boolean {
  try {
    return new URL(a).origin === new URL(b).origin
  } catch {
    return a.trim() === b.trim()
  }
}

function importProviders(
  current: AppConfig,
  next: AppConfig,
  value: unknown,
  known: ReadonlySet<string>,
  fileCustom: Record<string, unknown>,
  skipped: Set<string>,
  ignored: string[]
): void {
  if (!isRecord(value)) {
    ignored.push('providers')
    return
  }
  for (const [id, entry] of Object.entries(value)) {
    if (!known.has(id)) {
      skipped.add(skippedLabel(id, fileCustom))
      continue
    }
    if (!isRecord(entry)) {
      ignored.push(`providers.${id}`)
      continue
    }
    const fields: [keyof ProviderConfig, unknown][] = []
    for (const field of Object.keys(PROVIDER_FIELD_RULES) as (keyof ProviderConfig)[]) {
      if (PROVIDER_FIELD_RULES[field] !== 'export' || !own(entry, field)) continue
      const raw = entry[field]
      const schema = PROVIDER_SCHEMAS[field]
      const parsed = schema === undefined ? undefined : withoutFallback(schema).safeParse(raw)
      if (parsed === undefined || !parsed.success || isMachineBoundProviderValue(id, field, parsed.data)) {
        ignored.push(`providers.${id}.${field}`)
        continue
      }
      if (field === 'api_base_url') {
        const url = typeof parsed.data === 'string' ? parsed.data.trim() : ''
        // A key stored here is never sent to a server the file names: a provider that holds one
        // takes a new address only on the server it already uses.
        const here = current.providers[id]?.api_base_url ?? ''
        if (isCredentialBearingUrl(url) || (holdsKeyHere(current, id) && !sameOrigin(url, here))) {
          ignored.push(`providers.${id}.${field}`)
          continue
        }
        fields.push([field, url])
        continue
      }
      // A route that is not offered any more is the default one.
      if (field === 'free_route' && typeof parsed.data === 'string') {
        fields.push([field, resolveFreeRoute(parsed.data).id])
        continue
      }
      fields.push([field, parsed.data])
    }
    if (fields.length === 0) continue
    const target = Object.hasOwn(next.providers, id) ? next.providers[id] : undefined
    if (target === undefined) continue
    for (const [field, fieldValue] of fields) setField(target, field, fieldValue)
  }
}

function importCustomProviders(next: AppConfig, value: unknown, skipped: Set<string>, ignored: string[]): void {
  if (value === null) return
  if (!isRecord(value)) {
    ignored.push('custom_providers')
    return
  }
  const mine = next.custom_providers ?? {}
  for (const [id, entry] of Object.entries(value)) {
    const target = Object.hasOwn(mine, id) ? mine[id] : undefined
    const parsed = customProviderEntrySchema.safeParse(entry)
    if (target === undefined) {
      skipped.add(parsed.success && parsed.data.display_name.trim().length > 0 ? parsed.data.display_name.trim() : id)
      continue
    }
    if (!parsed.success || !Number.isInteger(parsed.data.color) || parsed.data.color < 0 || parsed.data.color > 0xffffffff) {
      ignored.push(`custom_providers.${id}`)
      continue
    }
    target.color = parsed.data.color
    // The same name rules as the page's own edit.
    const name = parsed.data.display_name.trim()
    const others = providerUniverse(Object.keys(mine))
      .filter((other) => other !== id)
      .map((other) => ({ id: other, label: providerLabel(other, mine) }))
    if (customProviderNameProblem(name, id, others) === null) target.display_name = name
    else if (name !== target.display_name) ignored.push(`custom_providers.${id}.display_name`)
  }
}

function importVisibleProviders(
  current: AppConfig,
  next: AppConfig,
  value: unknown,
  known: ReadonlySet<string>,
  fileCustom: Record<string, unknown>,
  fileProviders: unknown,
  ignored: string[]
): void {
  if (value === null) {
    next.visible_providers = null
    return
  }
  const accepted = acceptedTopLevel('visible_providers', value)
  if (accepted === undefined || !Array.isArray(accepted.value)) {
    ignored.push('visible_providers')
    return
  }
  const asked = accepted.value as string[]
  // Known here, once each.
  const list: string[] = []
  for (const id of asked) {
    if (!known.has(id) || list.includes(id)) continue
    list.push(id)
  }
  // A custom provider the file does not know keeps the visibility it has here.
  const customHere = Object.keys(current.custom_providers ?? {})
  const shownHere = visibleProviderIds(current.visible_providers, customHere)
  for (const id of customHere) {
    if (!own(fileCustom, id) && shownHere.includes(id) && !list.includes(id)) list.push(id)
  }
  // So does a built-in provider the file's build did not have: an export writes every provider it
  // knows under `providers`, so one missing there was never the file's to hide.
  if (isRecord(fileProviders)) {
    for (const id of shownHere) {
      if (customHere.includes(id) || own(fileProviders, id) || list.includes(id)) continue
      if (known.has(id)) list.push(id)
    }
  }
  if (asked.length > 0 && list.length === 0) {
    ignored.push('visible_providers')
    return
  }
  next.visible_providers = list.length === 0 ? null : list
}

/** What "Reset settings to defaults" makes of `current`: every reset key at `defaultConfig`'s value. */
export function planSettingsReset(
  current: AppConfig,
  normalize: (config: AppConfig) => AppConfig
): { next: AppConfig; differences: readonly SettingsDifference[] } {
  const next = structuredClone(current)
  const defaults = defaultConfig()
  for (const key of settingKeys()) {
    if (!SETTING_KEY_RULES[key].reset) continue
    const value = defaults[key]
    if (value === undefined) Reflect.deleteProperty(next, key)
    else setKey(next, key, structuredClone(value))
  }
  const normalized = normalize(next)
  return { next: normalized, differences: settingsDifferences(current, normalized) }
}

/** The appearance keys an import changes, for the renderer's theme transition. */
export function appearanceChanges(before: AppConfig, after: AppConfig): SettingsImportAppearance {
  const out: Record<string, unknown> = {}
  for (const key of APPEARANCE_KEYS) {
    if (!sameSettingValue(before[key], after[key])) out[key] = after[key]
  }
  // Every value here was held to the patch's own rule on its way in; checked once more all the same.
  const parsed = settingsImportAppearanceSchema.safeParse(out)
  return parsed.success ? parsed.data : {}
}

/** The name "Export settings…" suggests: `ai-prompt-writer-settings-<yyyy-mm-dd>.json`, local date. */
export function settingsFileName(now: Date): string {
  const pad = (value: number): string => String(value).padStart(2, '0')
  return `ai-prompt-writer-settings-${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}.json`
}

export type SettingsPreview =
  | { readonly status: 'refused'; readonly reason: SettingsImportRefusal }
  | {
      readonly status: 'ready'
      readonly token: string
      readonly fileName: string
      readonly appVersion: string
      readonly exportedAt: string
      readonly plan: SettingsImportPlan
      readonly appearance: SettingsImportAppearance
    }

export type SettingsApplyResult =
  | { readonly status: 'applied'; readonly changed: number; readonly config: AppConfig }
  | { readonly status: 'expired' }

/**
 * The service the `storage` domain calls. It holds at most one previewed import, by a token the
 * renderer echoes back on confirm; the import is planned again against the live config when it
 * is applied, so a setting changed in between is not lost.
 */
export class SettingsBackup {
  private pending: { readonly token: string; readonly settings: Record<string, unknown> } | null = null

  constructor(
    private readonly config: ConfigStore,
    private readonly appVersion: string,
    private readonly now: () => Date = () => systemClock.now(),
    private readonly newToken: () => string = randomUUID
  ) {}

  suggestedFileName(): string {
    return settingsFileName(this.now())
  }

  /** Writes the settings file to a path MAIN's own save dialog returned. */
  async exportTo(path: string): Promise<void> {
    const file = buildSettingsFile(this.config.get(), this.appVersion, this.now())
    await writeFileAtomically(path, `${JSON.stringify(file, null, 2)}\n`)
  }

  /** Reads a file MAIN's own open dialog returned, and plans its import without changing anything. */
  async preview(path: string): Promise<SettingsPreview> {
    this.pending = null
    let text: string
    try {
      const info = await stat(path)
      if (!info.isFile()) return { status: 'refused', reason: 'unreadable' }
      if (info.size > SETTINGS_FILE_MAX_BYTES) return { status: 'refused', reason: 'too-large' }
      text = await readFile(path, 'utf8')
    } catch {
      return { status: 'refused', reason: 'unreadable' }
    }
    const parsed = parseSettingsFile(text)
    if (!parsed.ok) return { status: 'refused', reason: parsed.reason }
    const current = this.config.get()
    const plan = planSettingsImport(current, parsed.file.settings, (config) => this.config.normalize(config))
    const token = this.newToken()
    this.pending = { token, settings: parsed.file.settings }
    return {
      status: 'ready',
      token,
      fileName: basename(path),
      appVersion: parsed.file.app_version,
      exportedAt: parsed.file.exported_at,
      plan,
      appearance: appearanceChanges(current, plan.next)
    }
  }

  /** Applies the previewed import, if `token` is still the one waiting. */
  apply(token: string): SettingsApplyResult {
    const pending = this.pending
    if (pending === null || pending.token !== token) return { status: 'expired' }
    this.pending = null
    const plan = planSettingsImport(this.config.get(), pending.settings, (config) => this.config.normalize(config))
    const config = this.config.replace(plan.next)
    return { status: 'applied', changed: plan.differences.length, config }
  }

  /** Forgets a previewed import the user cancelled. */
  discard(): void {
    this.pending = null
  }

  /** "Reset settings to defaults". */
  reset(): { changed: number; config: AppConfig } {
    const plan = planSettingsReset(this.config.get(), (config) => this.config.normalize(config))
    const config = this.config.replace(plan.next)
    return { changed: plan.differences.length, config }
  }
}
