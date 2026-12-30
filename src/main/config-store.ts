import { copyFileSync, existsSync, readFileSync } from 'node:fs'
import {
  BUILT_IN_PROVIDERS,
  EXCLUDED_PROVIDERS,
  configSchema,
  defaultConfig,
  defaultVisibleProviders,
  providerConfigSchema,
  visibleProviderIds,
  type AppConfig,
  type ProviderConfig, } from '@shared/config'
import { systemClock } from '@shared/clock'
import { writeFileAtomicallySync } from './atomic-write'
import type { AppPaths } from './paths'
import { stripBom } from './strip-bom'

/**
 * Owner of `config.json`. secrets at rest live in MAIN
 * and the renderer only ever sees a redacted copy.
 *
 * Load/save semantics mirror StorageService.loadConfig/saveConfig,
 * including the two-space pretty printing.
 *
 * This fixes one thing the original does: an unparseable `config.json` there
 * silently becomes a defaults file, taking every API key and setting with it.
 * Here the unreadable bytes are backed up and left alone. See `load`.
 */
export class ConfigStore {
  private config: AppConfig

  constructor(private readonly paths: AppPaths) {
    this.config = this.load()
  }

  private load(): AppConfig {
    if (!existsSync(this.paths.configFile)) {
      const fresh = defaultConfig()
      this.writeFile(fresh)
      return this.migrate(fresh)
    }
    let config: AppConfig
    try {
      const parsed: unknown = JSON.parse(stripBom(readFileSync(this.paths.configFile, 'utf8')))
      config = this.migrate(configSchema.parse(parsed))
    } catch (cause) {
      // The original reset to defaults **and writes them back**
      // (61-85 via `catch { return _defaultConfig; }`
      // plus the save on the next mutation). That destroys the user's API keys
      // and every setting whenever the file merely failed to *parse* — which a
      // single leading byte-order mark used to be enough to cause.
      //
      // The BOM half is fixed above. This half is fixed here: the unreadable
      // file is copied to a timestamped sibling and left in place. Nothing on
      // this path writes over `config.json`; defaults are used in memory only,
      // so a user who quits without changing a setting still has their file.
      this.backUpUnreadableConfig(cause)
      return this.migrate(defaultConfig())
    }
    return config
  }

  /**
   * Copies `config.json` to `config.corrupt-<timestamp>.json` and says so on
   * stderr. Best effort: if the copy itself fails there is nothing further to
   * do, and refusing to start would be worse than starting on defaults.
   */
  private backUpUnreadableConfig(cause: unknown): void {
    const reason = cause instanceof Error ? cause.message : String(cause)
    const stamp = systemClock.now().toISOString().replace(/[:.]/gu, '-')
    const backup = this.paths.configFile.replace(/\.json$/u, '') + `.corrupt-${stamp}.json`
    try {
      copyFileSync(this.paths.configFile, backup)
      console.error(
        `config.json could not be read (${reason}); it was left in place and copied to ${backup}. Running on defaults for this session.`
      )
    } catch (copyFailure) {
      const detail =
        copyFailure instanceof Error ? copyFailure.message : String(copyFailure)
      console.error(
        `config.json could not be read (${reason}) and could not be backed up (${detail}); it was left untouched. Running on defaults for this session.`
      )
    }
  }

  /**
   * ConfigProvider.initialize: ensure new
   * providers exist, migrate the legacy root-level Google key, and repoint the
   * Free provider away from the removed g4f.space relay.
   */
  private migrate(config: AppConfig): AppConfig {
    this.migrateCustomProviderCollisions(config)
    this.ensureAllProviders(config)

    const legacyKey = config.google_api_key
    if (legacyKey && legacyKey.length > 0) {
      const google = config.providers['Google']
      if (google && (!google.api_key || google.api_key.length === 0)) {
        google.api_key = legacyKey
      }
    }

    return config
  }

  /**
   * `ConfigProvider._migrateCustomProviderCollisions`.
   *
   * A user who added a custom provider by hand under a name that has since
   * shipped as a built-in (OmniRoute is the first) would otherwise see it twice
   * in every picker. Only the **metadata** entry in `custom_providers` is
   * dropped: the saved `providers[name]` base URL and API key stay, so the
   * promoted provider keeps whatever the user already configured.
   */
  private migrateCustomProviderCollisions(config: AppConfig): void {
    const custom = config.custom_providers
    if (!custom) return
    for (const name of Object.keys(custom)) {
      if (BUILT_IN_PROVIDERS.includes(name)) delete custom[name]
    }
    if (Object.keys(custom).length === 0) config.custom_providers = null
  }

  /**
   * `ConfigProvider._ensureAllProviders`.
   *
   * A genuinely new provider is also appended to a persisted
   * `visible_providers` list — otherwise it would stay hidden from the picker
   * for every existing user until they found the toggle in API Settings.
   * `EXCLUDED_PROVIDERS` members are never made visible.
   */
  private ensureAllProviders(config: AppConfig): void {
    const defaults = defaultConfig().providers
    const visible = config.visible_providers
    for (const [name, provider] of Object.entries(defaults)) {
      const isNew = config.providers[name] === undefined
      if (isNew) config.providers[name] = provider
      if (
        isNew &&
        visible !== null &&
        visible !== undefined &&
        !visible.includes(name) &&
        !EXCLUDED_PROVIDERS.includes(name)
      ) {
        visible.push(name)
      }
    }
  }

  private writeFile(config: AppConfig): void {
    writeFileAtomicallySync(this.paths.configFile, JSON.stringify(config, null, 2))
  }

  get(): AppConfig {
    return this.config
  }

  save(): void {
    this.writeFile(this.config)
  }

  /**
   * Applies `fn` and saves. A save that fails (a `config.json` another process still
   * holds after the writer's waits is kept, not replaced) takes the change back out of the live
   * object, in place, and throws: MAIN never runs on, or later saves, a setting that was not
   * stored.
   */
  mutate(fn: (config: AppConfig) => void): AppConfig {
    const before = structuredClone(this.config)
    fn(this.config)
    try {
      this.save()
    } catch (error) {
      const live: Record<string, unknown> = this.config
      for (const key of Object.keys(live)) {
        if (!Object.hasOwn(before, key)) Reflect.deleteProperty(live, key)
      }
      Object.assign(this.config, before)
      throw error
    }
    return this.config
  }

  /**
   * The repairs every load applies (new providers, the Free route, a hidden CLI
   * engine, custom-provider collisions), applied to a whole config built elsewhere — a settings
   * import or a reset — before it is previewed and stored.
   */
  normalize(config: AppConfig): AppConfig {
    return this.migrate(config)
  }

  /**
   * Puts a whole config built elsewhere in place and saves it. The live object is
   * updated in place rather than swapped, so whatever holds it sees the new values.
   */
  replace(next: AppConfig): AppConfig {
    return this.mutate((config) => {
      const live: Record<string, unknown> = config
      for (const key of Object.keys(live)) {
        if (!Object.hasOwn(next, key)) Reflect.deleteProperty(live, key)
      }
      Object.assign(config, structuredClone(next))
    })
  }

  providerConfig(provider: string): ProviderConfig {
    const existing = this.config.providers[provider]
    if (existing) return existing
    const created = providerConfigSchema.parse({ api_base_url: '', selected_models: [] })
    this.config.providers[provider] = created
    return created
  }

  /**
   * All provider names: built-in + user-defined custom.
   *
   * De-duplicated through a `Set`: a custom provider whose name later shipped
   * as a built-in must not appear twice, or the picker renders two options with
   * the same value. `migrateCustomProviderCollisions` already drops those on
   * load; this is the second line of defence for a `custom_providers` entry
   * added in-session.
   */
  providerOptions(): string[] {
    return defaultVisibleProviders(Object.keys(this.config.custom_providers ?? {}))
  }

  /**
   * Providers shown in the picker. Falls back to `providerOptions` when the
   * persisted list is null/empty, and drops stale names. The rule is
   * the shared `visibleProviderIds`, the same one the renderer's store uses, so
   * a CLI engine shows only when its id is literally persisted.
   */
  visibleProviders(): string[] {
    return visibleProviderIds(
      this.config.visible_providers,
      Object.keys(this.config.custom_providers ?? {})
    )
  }

  /** Currently selected provider, coerced into the visible set. */
  currentProvider(): string {
    const visible = this.visibleProviders()
    const current = this.config.api_provider
    if (visible.includes(current)) return current
    return visible[0] ?? BUILT_IN_PROVIDERS[0]!
  }

  isCustomProvider(name: string): boolean {
    return Object.hasOwn(this.config.custom_providers ?? {}, name)
  }
}
