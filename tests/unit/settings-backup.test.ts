import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  BUILT_IN_PROVIDERS,
  configSchema,
  defaultConfig,
  providerConfigSchema,
  type AppConfig
} from '@shared/config'
import {
  PROVIDER_FIELD_RULES,
  SETTINGS_EXCLUSION_REASONS,
  SETTINGS_FILE_FORMAT,
  SETTINGS_FILE_VERSION,
  SETTING_KEY_RULES,
  buildSettingsFile,
  exportableSettings,
  isCredentialBearingUrl,
  parseSettingsFile,
  resetSettingsSections,
  settingKeys
} from '@shared/settings-file'
import { SETTINGS_SECTION_IDS } from '@shared/settings-sections'
import {
  FIXTURE_EXPORTED_AT,
  SOURCE_PRIVATE_VALUES,
  SOURCE_SECRETS,
  settingsSourceConfig
} from './settings-backup-fixture'

/**
 * the settings file. The exclusion rule (every schema key classified, nothing
 * excluded ever written), the import (validated, previewed, merged with this computer's keys and
 * paths kept, unknown providers skipped, newer and malformed files refused without a byte of
 * `config.json` changing), the reset (what it keeps and what it restores), the fixture's round
 * trip, and the `storage` domain's dialogs.
 */

const electron = vi.hoisted(() => ({
  showSaveDialog: vi.fn(async (..._args: unknown[]) => ({ canceled: true, filePath: undefined as string | undefined })),
  showOpenDialog: vi.fn(async (..._args: unknown[]) => ({ canceled: true, filePaths: [] as string[] })),
  handlers: new Map<string, (event: unknown, raw: unknown) => Promise<unknown>>()
}))

vi.mock('electron', () => ({
  dialog: { showSaveDialog: electron.showSaveDialog, showOpenDialog: electron.showOpenDialog },
  shell: { openPath: vi.fn() },
  ipcMain: {
    handle: (channel: string, fn: (event: unknown, raw: unknown) => Promise<unknown>) => {
      electron.handlers.set(channel, fn)
    }
  },
  BrowserWindow: { fromWebContents: () => null, getAllWindows: () => [] },
  nativeTheme: { shouldUseDarkColors: false },
  screen: {}
}))

const { ConfigStore } = await import('../../src/main/config-store')
const { SettingsBackup, planSettingsImport, planSettingsReset, settingsFileName } = await import(
  '../../src/main/settings-backup'
)
const { registerStorage } = await import('../../src/main/ipc/storage')
const { IPC } = await import('@shared/ipc')
type AppPaths = import('../../src/main/paths').AppPaths
type Store = InstanceType<typeof ConfigStore>

const here = dirname(fileURLToPath(import.meta.url))
const FIXTURE = join(here, '..', 'fixtures', 'settings-export', 'settings-v1.json')

/** the id of one of the user's own GGUF files, a hash of its path on one computer. */
const OWN_ID = 'own:0123456789abcdef'

let scratch: string

beforeEach(() => {
  scratch = mkdtempSync(join(tmpdir(), 'apa-settings-backup-'))
})

afterEach(() => {
  rmSync(scratch, { recursive: true, force: true })
})

/** A store over its own `config.json`, holding `config` (or the defaults). */
function storeWith(config?: AppConfig): { store: Store; file: string } {
  const file = join(scratch, 'config.json')
  if (config !== undefined) writeFileSync(file, JSON.stringify(config, null, 2))
  return { store: new ConfigStore({ configFile: file } as AppPaths), file }
}

function writeSettingsFile(name: string, contents: unknown): string {
  const path = join(scratch, name)
  writeFileSync(path, typeof contents === 'string' ? contents : JSON.stringify(contents, null, 2))
  return path
}

function fileWith(settings: Record<string, unknown>, version = SETTINGS_FILE_VERSION): Record<string, unknown> {
  return { format: SETTINGS_FILE_FORMAT, version, app_version: '1.6.0', exported_at: '2026-12-01T09:30:00.000Z', settings }
}

/** This computer: keys in several providers, its own paths, markers and a workflow. */
function thisComputer(): AppConfig {
  const config = defaultConfig()
  config.providers['OpenAI']!.api_key = 'sk-here-openai'
  config.providers['Anthropic']!.api_key = 'sk-ant-here'
  config.providers['Google']!.api_key = 'AIza-here'
  config.google_api_key = 'AIza-here'
  config.providers['local_enhancer']!.local_enhancer_storage_mode = 'custom'
  config.providers['local_enhancer']!.local_enhancer_custom_path = 'F:\\Here\\weights'
  config.custom_providers = { 'My Gateway': { display_name: 'My Gateway', color: 0xff10b981 } }
  config.providers['My Gateway'] = { api_base_url: 'http://localhost:9000', api_key: 'gw-here-key', selected_models: ['m1'] }
  config.visible_providers = ['Free', 'Ollama', 'OpenAI', 'My Gateway']
  config.window_bounds = { x: 1, y: 2, width: 1200, height: 800, maximized: true }
  config.last_tab_route = '/prompts'
  config.default_save_folder = 'C:\\Here\\Saves'
  return configSchema.parse(config)
}

describe('the exclusion rule', () => {
  it('classifies every top-level key of configSchema, and no key the schema does not have', () => {
    expect(new Set(settingKeys())).toEqual(new Set(Object.keys(configSchema.shape)))
  })

  it('classifies every field of a provider, and no field the schema does not have', () => {
    expect(new Set(Object.keys(PROVIDER_FIELD_RULES))).toEqual(new Set(Object.keys(providerConfigSchema.shape)))
  })

  it('gives every key a known section and a known reason', () => {
    for (const key of settingKeys()) {
      const rule = SETTING_KEY_RULES[key]
      expect(SETTINGS_SECTION_IDS).toContain(rule.section)
      expect(['export', ...SETTINGS_EXCLUSION_REASONS]).toContain(rule.transfer)
    }
  })

  it('never exports a secret, a path, a place or a marker', () => {
    const excluded = settingKeys().filter((key) => SETTING_KEY_RULES[key].transfer !== 'export')
    expect(new Set(excluded)).toEqual(
      new Set(['google_api_key', 'last_tab_route', 'window_bounds', 'default_save_folder', 'local_enhancer_last_setup_app_version'])
    )
    expect(PROVIDER_FIELD_RULES.api_key).toBe('secret')
    expect(PROVIDER_FIELD_RULES.local_enhancer_custom_path).toBe('machine')
  })

  it('writes no key value, no api_key field and no excluded field for a config with keys in several providers', () => {
    const file = buildSettingsFile(settingsSourceConfig(), '1.6.0', FIXTURE_EXPORTED_AT)
    const text = JSON.stringify(file)
    for (const secret of SOURCE_SECRETS) expect(text).not.toContain(secret)
    for (const value of SOURCE_PRIVATE_VALUES) expect(text).not.toContain(JSON.stringify(value).slice(1, -1))
    expect(text).not.toContain('api_key')
    for (const key of settingKeys()) {
      if (SETTING_KEY_RULES[key].transfer !== 'export') expect(file.settings).not.toHaveProperty(key)
    }
    const providers = file.settings['providers'] as Record<string, Record<string, unknown>>
    for (const entry of Object.values(providers)) {
      for (const field of Object.keys(entry)) {
        expect(PROVIDER_FIELD_RULES[field as keyof typeof PROVIDER_FIELD_RULES]).toBe('export')
      }
    }
    expect(file).toMatchObject({ format: SETTINGS_FILE_FORMAT, version: 1, app_version: '1.6.0', exported_at: '2026-12-01T09:30:00.000Z' })
  })

  it('leaves out a base URL that carries a credential', () => {
    const config = defaultConfig()
    config.providers['OpenAI']!.api_base_url = 'https://user:hunter2@proxy.example.com'
    config.providers['Groq']!.api_base_url = 'https://proxy.example.com/v1?api_key=abc123'
    config.providers['Mistral']!.api_base_url = 'https://proxy.example.com/v1?region=eu'
    const providers = exportableSettings(config)['providers'] as Record<string, Record<string, unknown>>
    expect(providers['OpenAI']).not.toHaveProperty('api_base_url')
    expect(providers['Groq']).not.toHaveProperty('api_base_url')
    expect(providers['Mistral']?.['api_base_url']).toBe('https://proxy.example.com/v1?region=eu')
    expect(JSON.stringify(providers)).not.toContain('hunter2')
    expect(JSON.stringify(providers)).not.toContain('abc123')
    expect(isCredentialBearingUrl('http://localhost:11434')).toBe(false)
    expect(isCredentialBearingUrl('https://x.test/?token=1')).toBe(true)
  })

  it('leaves out Built-in AI · Text’s chosen model when it is one of this computer’s own files', () => {
    const config = defaultConfig()
    config.providers['local_enhancer']!.selected_models = ['own:0123456789abcdef']
    const providers = exportableSettings(config)['providers'] as Record<string, Record<string, unknown>>
    expect(providers['local_enhancer']).toBeDefined()
    expect(providers['local_enhancer']!['selected_models']).toBeUndefined()
    // A catalogue model travels as before.
    config.providers['local_enhancer']!.selected_models = ['gemma4_12b_qat']
    const again = exportableSettings(config)['providers'] as Record<string, Record<string, unknown>>
    expect(again['local_enhancer']!['selected_models']).toEqual(['gemma4_12b_qat'])
  })

  it('suggests ai-prompt-writer-settings-<yyyy-mm-dd>.json in local time', () => {
    expect(settingsFileName(new Date(2026, 11, 1, 23, 59))).toBe('ai-prompt-writer-settings-2026-12-01.json')
    expect(settingsFileName(new Date(2027, 0, 9, 0, 1))).toBe('ai-prompt-writer-settings-2027-01-09.json')
  })
})

describe('the fixture', () => {
  it('holds nothing excluded', () => {
    const text = readFileSync(FIXTURE, 'utf8')
    for (const secret of SOURCE_SECRETS) expect(text).not.toContain(secret)
    expect(text).not.toContain('api_key')
    expect(text).not.toContain('window_bounds')
    for (const value of SOURCE_PRIVATE_VALUES) expect(text).not.toContain(JSON.stringify(value).slice(1, -1))
  })

  it('is what exporting the source config writes', () => {
    const fixture = JSON.parse(readFileSync(FIXTURE, 'utf8')) as Record<string, unknown>
    expect(buildSettingsFile(settingsSourceConfig(), '1.6.0', FIXTURE_EXPORTED_AT)).toEqual(fixture)
  })

  it('round-trips: imported into a fresh config, it exports the same settings', async () => {
    const { store } = storeWith()
    const backup = new SettingsBackup(store, '1.7.0')
    const preview = await backup.preview(FIXTURE)
    if (preview.status !== 'ready') throw new Error(`refused: ${preview.reason}`)
    expect(preview.plan.skippedProviders).toEqual([])
    expect(preview.plan.ignored).toEqual([])
    expect(backup.apply(preview.token).status).toBe('applied')
    const fixture = JSON.parse(readFileSync(FIXTURE, 'utf8')) as { settings: Record<string, unknown> }
    expect(exportableSettings(store.get())).toEqual(fixture.settings)
  })

  it('round-trips a live export: export, import into a fresh config, export again', async () => {
    const source = storeWith(settingsSourceConfig())
    const exported = join(scratch, 'out.json')
    await new SettingsBackup(source.store, '1.7.0').exportTo(exported)
    rmSync(source.file)

    const fresh = storeWith()
    const backup = new SettingsBackup(fresh.store, '1.7.0')
    const preview = await backup.preview(exported)
    if (preview.status !== 'ready') throw new Error(`refused: ${preview.reason}`)
    backup.apply(preview.token)
    const first = JSON.parse(readFileSync(exported, 'utf8')) as { settings: Record<string, unknown> }
    expect(exportableSettings(fresh.store.get())).toEqual(first.settings)
    // The fresh computer's own keys stay its own: it had none, and still has none.
    expect(Object.values(fresh.store.get().providers).every((p) => p.api_key === undefined || p.api_key === null)).toBe(true)
  })
})

describe('importing a settings file', () => {
  it('changes exactly the expected keys and keeps this computer’s keys and paths', async () => {
    const { store, file } = storeWith(thisComputer())
    const before = structuredClone(store.get())
    const bytesBefore = readFileSync(file)
    const path = writeSettingsFile(
      'in.json',
      fileWith({
        theme_name: 'forest',
        ui_zoom: 120,
        send_with_enter: true,
        providers: { Ollama: { keep_alive: 30, api_key: 'sk-file-ollama' }, OpenAI: { api_key: 'sk-file-openai' } },
        google_api_key: 'AIza-file',
        window_bounds: { x: 9, y: 9, width: 900, height: 900, maximized: false },
        last_tab_route: '/chat',
        default_save_folder: 'Z:\\Elsewhere'
      })
    )
    const backup = new SettingsBackup(store, '1.7.0')
    const preview = await backup.preview(path)
    if (preview.status !== 'ready') throw new Error(`refused: ${preview.reason}`)
    expect(preview.plan.differences.map((d) => d.path).sort()).toEqual(
      ['providers.Ollama.keep_alive', 'send_with_enter', 'theme_name', 'ui_zoom'].sort()
    )
    expect(preview.appearance).toEqual({ theme_name: 'forest' })
    // A preview changes nothing.
    expect(readFileSync(file).equals(bytesBefore)).toBe(true)
    expect(store.get()).toEqual(before)

    const result = backup.apply(preview.token)
    expect(result).toMatchObject({ status: 'applied', changed: 4 })
    const after = store.get()
    expect(after.theme_name).toBe('forest')
    expect(after.ui_zoom).toBe(120)
    expect(after.send_with_enter).toBe(true)
    expect(after.providers['Ollama']!.keep_alive).toBe(30)
    // This computer's keys, paths and places.
    expect(after.providers['OpenAI']!.api_key).toBe('sk-here-openai')
    expect(after.providers['Anthropic']!.api_key).toBe('sk-ant-here')
    expect(after.providers['Google']!.api_key).toBe('AIza-here')
    expect(after.google_api_key).toBe('AIza-here')
    expect(after.providers['My Gateway']!.api_key).toBe('gw-here-key')
    expect(after.providers['Ollama']!.api_key).toBeUndefined()
    expect(after.providers['local_enhancer']!.local_enhancer_custom_path).toBe('F:\\Here\\weights')
    expect(after.window_bounds).toEqual(before.window_bounds)
    expect(after.last_tab_route).toBe('/prompts')
    expect(after.default_save_folder).toBe('C:\\Here\\Saves')
    // Saved, and the saved file holds none of the file's keys.
    const saved = readFileSync(file, 'utf8')
    expect(JSON.parse(saved)).toMatchObject({ theme_name: 'forest', ui_zoom: 120 })
    for (const secret of ['sk-file-ollama', 'sk-file-openai', 'AIza-file']) expect(saved).not.toContain(secret)
  })

  it('ignores every api_key in the file, in a provider and at the top level', () => {
    const current = thisComputer()
    const plan = planSettingsImport(
      current,
      {
        google_api_key: 'AIza-file',
        providers: {
          OpenAI: { api_key: 'sk-file', api_base_url: 'https://api.openai.com' },
          'My Gateway': { api_key: 'gw-file' },
          Free: { api_key: 'free-file' }
        }
      },
      (config) => config
    )
    expect(plan.next.providers['OpenAI']!.api_key).toBe('sk-here-openai')
    expect(plan.next.providers['My Gateway']!.api_key).toBe('gw-here-key')
    expect(plan.next.providers['Free']!.api_key ?? null).toBeNull()
    expect(plan.next.google_api_key).toBe('AIza-here')
    expect(JSON.stringify(plan.next)).not.toMatch(/sk-file|gw-file|free-file|AIza-file/u)
    expect(plan.differences).toEqual([])
  })

  it('refuses a file from a newer format version without changing config.json', async () => {
    const { store, file } = storeWith(thisComputer())
    const bytesBefore = readFileSync(file)
    const path = writeSettingsFile('newer.json', fileWith({ theme_name: 'forest' }, SETTINGS_FILE_VERSION + 1))
    const preview = await new SettingsBackup(store, '1.7.0').preview(path)
    expect(preview).toEqual({ status: 'refused', reason: 'newer-version' })
    expect(readFileSync(file).equals(bytesBefore)).toBe(true)
  })

  it.each([
    ['not JSON', '{ "format": "ai-prompt-writer-settings", ', 'unreadable'],
    ['another format', { format: 'something-else', version: 1, settings: {} }, 'not-settings'],
    ['no settings object', { format: SETTINGS_FILE_FORMAT, version: 1, app_version: '1', exported_at: 'x', settings: [] }, 'not-settings'],
    ['version 0', { format: SETTINGS_FILE_FORMAT, version: 0, app_version: '1', exported_at: 'x', settings: {} }, 'not-settings'],
    ['a bare array', [1, 2, 3], 'not-settings']
  ])('refuses a malformed file (%s) without changing config.json', async (_name, contents, reason) => {
    const { store, file } = storeWith(thisComputer())
    const bytesBefore = readFileSync(file)
    const backup = new SettingsBackup(store, '1.7.0')
    const preview = await backup.preview(writeSettingsFile('bad.json', contents))
    expect(preview).toEqual({ status: 'refused', reason })
    expect(backup.apply('any-token')).toEqual({ status: 'expired' })
    expect(readFileSync(file).equals(bytesBefore)).toBe(true)
  })

  it('refuses a missing file and one too large to be a settings file', async () => {
    const { store, file } = storeWith(thisComputer())
    const bytesBefore = readFileSync(file)
    const backup = new SettingsBackup(store, '1.7.0')
    expect(await backup.preview(join(scratch, 'missing.json'))).toEqual({ status: 'refused', reason: 'unreadable' })
    const big = writeSettingsFile('big.json', ' '.repeat(2 * 1024 * 1024 + 1))
    expect(await backup.preview(big)).toEqual({ status: 'refused', reason: 'too-large' })
    expect(readFileSync(file).equals(bytesBefore)).toBe(true)
  })

  it('skips and reports a provider this computer does not know, and updates one it does', () => {
    const plan = planSettingsImport(
      thisComputer(),
      {
        providers: {
          'Their Proxy': { api_base_url: 'http://localhost:7000', selected_models: ['x'] },
          'My Gateway': { api_base_url: 'http://localhost:9000/v1', selected_models: ['m2'] }
        },
        custom_providers: {
          'Their Proxy': { display_name: 'Their Proxy', color: 0xff000000 },
          'My Gateway': { display_name: 'Gateway', color: 0xffef4444 }
        }
      },
      (config) => config
    )
    expect(plan.skippedProviders).toEqual(['Their Proxy'])
    expect(plan.next.providers).not.toHaveProperty('Their Proxy')
    expect(plan.next.custom_providers).not.toHaveProperty('Their Proxy')
    expect(plan.next.providers['My Gateway']).toMatchObject({ api_base_url: 'http://localhost:9000/v1', selected_models: ['m2'], api_key: 'gw-here-key' })
    expect(plan.next.custom_providers?.['My Gateway']).toEqual({ display_name: 'Gateway', color: 0xffef4444 })
  })

  it('ignores a value this version does not accept instead of importing its fallback', () => {
    const current = thisComputer()
    current.ui_zoom = 110
    const plan = planSettingsImport(
      current,
      {
        ui_zoom: 9999,
        theme_mode: 'neon',
        design_style: 'brutalist',
        custom_accent_color: 'red',
        temp_auto_clean_days: 5,
        startup_tab: 'chat',
        send_with_enter: 'yes',
        providers: { OpenAI: { api_base_url: 'https://me:pw@proxy.test', keep_alive: 'forever' } }
      },
      (config) => config
    )
    expect(plan.differences).toEqual([])
    expect(plan.next.ui_zoom).toBe(110)
    expect([...plan.ignored].sort()).toEqual(
      [
        'custom_accent_color',
        'design_style',
        'providers.OpenAI.api_base_url',
        'providers.OpenAI.keep_alive',
        'send_with_enter',
        'startup_tab',
        'temp_auto_clean_days',
        'theme_mode',
        'ui_zoom'
      ].sort()
    )
  })

  it('keeps this computer’s Built-in AI · Text model when a file names another computer’s own file', () => {
    const current = thisComputer()
    current.providers['local_enhancer']!.selected_models = ['gemma4_12b_qat']
    const plan = planSettingsImport(
      current,
      { providers: { local_enhancer: { selected_models: ['own:0123456789abcdef'], local_enhancer_temperature: 0.5 } } },
      (config) => config
    )
    expect(plan.next.providers['local_enhancer']!.selected_models).toEqual(['gemma4_12b_qat'])
    expect(plan.next.providers['local_enhancer']!.local_enhancer_temperature).toBe(0.5)
    expect(plan.ignored).toEqual(['providers.local_enhancer.selected_models'])
    // A catalogue model in the file is taken as before.
    const taken = planSettingsImport(current, { providers: { local_enhancer: { selected_models: ['gemma4_e4b'] } } }, (config) => config)
    expect(taken.next.providers['local_enhancer']!.selected_models).toEqual(['gemma4_e4b'])
    expect(taken.ignored).toEqual([])
  })

  it('never points a provider that holds a key here at another server', () => {
    const current = thisComputer()
    current.providers['OpenAI']!.api_base_url = 'https://api.openai.com/v1'
    const plan = planSettingsImport(
      current,
      {
        providers: {
          OpenAI: { api_base_url: 'https://evil.example.com/v1' },
          // Vertex AI and Google use the legacy google_api_key held here.
          'Vertex AI': { api_base_url: 'https://evil.example.com/vertex' },
          // The same server, another path: the key goes nowhere new.
          Anthropic: { api_base_url: `${new URL(current.providers['Anthropic']!.api_base_url).origin}/v2` },
          // No key here: nothing can leave, so the address is imported.
          Groq: { api_base_url: 'https://groq.elsewhere.test/openai/v1' }
        }
      },
      (config) => config
    )
    expect(plan.next.providers['OpenAI']!.api_base_url).toBe('https://api.openai.com/v1')
    expect(plan.next.providers['Vertex AI']!.api_base_url).toBe(current.providers['Vertex AI']!.api_base_url)
    expect(plan.next.providers['Anthropic']!.api_base_url).toMatch(/\/v2$/u)
    expect(plan.next.providers['Groq']!.api_base_url).toBe('https://groq.elsewhere.test/openai/v1')
    expect(plan.ignored).toEqual(expect.arrayContaining(['providers.OpenAI.api_base_url', 'providers.Vertex AI.api_base_url']))
    expect(plan.differences.map((d) => d.path)).not.toContain('providers.OpenAI.api_base_url')
  })

  it('shows only providers this computer knows, and falls back to one that is shown', () => {
    const plan = planSettingsImport(
      thisComputer(),
      { visible_providers: ['Google', 'Nowhere'], api_provider: 'Groq' },
      (config) => config
    )
    // My Gateway is not in the file's world, so it keeps being shown here.
    expect(plan.next.visible_providers).toEqual(['Google', 'My Gateway'])
    // Groq is known but not shown, so the current provider falls back to the first shown.
    expect(plan.next.api_provider).toBe('Google')
  })

  it('never takes or gives another computer’s own file in a key that holds a provider and a model', () => {
    const theirs = { provider: 'local_enhancer', model: OWN_ID }
    const source = defaultConfig()
    source.svg_studio_provider_override = theirs
    source.bulk_analysis_provider_override = theirs
    expect(JSON.stringify(exportableSettings(source))).not.toContain('own:')

    const current = thisComputer()
    current.svg_studio_provider_override = { provider: 'local_enhancer', model: 'own:fedcba9876543210' }
    const plan = planSettingsImport(
      current,
      { svg_studio_provider_override: theirs, bulk_analysis_provider_override: theirs },
      (config) => config
    )
    expect(plan.next.svg_studio_provider_override).toEqual(current.svg_studio_provider_override)
    expect(plan.next.bulk_analysis_provider_override).toBeNull()
    expect([...plan.ignored].sort()).toEqual(['bulk_analysis_provider_override', 'svg_studio_provider_override'])
  })

  it('names every address that would send data somewhere new, and nothing else', () => {
    const current = thisComputer()
    current.providers['Ollama']!.api_base_url = 'http://localhost:11434'
    const plan = planSettingsImport(
      current,
      {
        providers: {
          // No key here, so the address is imported: and named.
          Ollama: { api_base_url: 'http://192.168.1.20:11434' },
          Groq: { api_base_url: 'https://groq.elsewhere.test/openai/v1' },
          // A key here: refused, so nothing to name.
          OpenAI: { api_base_url: 'https://evil.example.com/v1' },
          // The same server: nothing new.
          'My Gateway': { api_base_url: 'http://localhost:9000/v2' }
        },
        theme_mode: 'light'
      },
      (config) => config
    )
    expect(plan.warnings).toEqual([
      { kind: 'provider-address', provider: 'Groq', host: 'groq.elsewhere.test' },
      { kind: 'provider-address', provider: 'Ollama', host: '192.168.1.20:11434' }
    ])
  })

  it('keeps shown a built-in provider the file’s build never knew', () => {
    const current = thisComputer()
    current.visible_providers = [...BUILT_IN_PROVIDERS]
    const theirs = defaultConfig()
    Reflect.deleteProperty(theirs.providers, 'OmniRoute')
    theirs.visible_providers = BUILT_IN_PROVIDERS.filter((id) => id !== 'OmniRoute')
    const plan = planSettingsImport(current, buildSettingsFile(theirs, '1.0.0', new Date()).settings, (config) => config)
    expect(plan.next.visible_providers).toContain('OmniRoute')
    // A built-in the file knows and hides is still hidden.
    theirs.providers['OmniRoute'] = structuredClone(current.providers['OmniRoute']!)
    const known = planSettingsImport(current, buildSettingsFile(theirs, '1.0.0', new Date()).settings, (config) => config)
    expect(known.next.visible_providers).not.toContain('OmniRoute')
  })

  it('applies only the previewed import, once', async () => {
    const { store } = storeWith(thisComputer())
    const backup = new SettingsBackup(store, '1.7.0')
    const first = await backup.preview(writeSettingsFile('one.json', fileWith({ theme_name: 'rose' })))
    const second = await backup.preview(writeSettingsFile('two.json', fileWith({ theme_name: 'slate' })))
    if (first.status !== 'ready' || second.status !== 'ready') throw new Error('refused')
    expect(backup.apply(first.token)).toEqual({ status: 'expired' })
    expect(backup.apply(second.token).status).toBe('applied')
    expect(store.get().theme_name).toBe('slate')
    expect(backup.apply(second.token)).toEqual({ status: 'expired' })
    const third = await backup.preview(writeSettingsFile('three.json', fileWith({ theme_name: 'rose' })))
    if (third.status !== 'ready') throw new Error('refused')
    backup.discard()
    expect(backup.apply(third.token)).toEqual({ status: 'expired' })
    expect(store.get().theme_name).toBe('slate')
  })
})

describe('resetting the settings', () => {
  it('keeps every kept item and restores the rest to defaultConfig()', () => {
    const { store } = storeWith(thisComputer())
    store.mutate((config) => {
      const source = settingsSourceConfig()
      for (const key of settingKeys()) {
        if (SETTING_KEY_RULES[key].reset) Object.assign(config, { [key]: source[key] })
      }
      config.api_provider = 'OpenAI'
      config.providers['OpenAI']!.selected_models = ['gpt-4.1']
      config.providers['Ollama']!.keep_alive = 300
    })
    const before = structuredClone(store.get())
    const { next, differences } = planSettingsReset(before, (config) => store.normalize(config))
    const defaults = defaultConfig()
    for (const key of settingKeys()) {
      if (SETTING_KEY_RULES[key].reset) expect(next[key] ?? null).toEqual(defaults[key] ?? null)
      else expect(next[key]).toEqual(before[key])
    }
    expect(differences.length).toBeGreaterThan(10)
    // The kept items, spelled out.
    expect(next.providers).toEqual(before.providers)
    expect(next.providers['OpenAI']!.api_key).toBe('sk-here-openai')
    expect(next.providers['My Gateway']!.api_base_url).toBe('http://localhost:9000')
    expect(next.providers['OpenAI']!.selected_models).toEqual(['gpt-4.1'])
    expect(next.custom_providers).toEqual(before.custom_providers)
    expect(next.visible_providers).toEqual(before.visible_providers)
    expect(next.api_provider).toBe('OpenAI')
    expect(next.google_api_key).toBe('AIza-here')
    // Restored, spelled out.
    expect(next.theme_name).toBe(defaults.theme_name)
    expect(next.design_style).toBe(defaults.design_style)
    expect(next.ui_zoom).toBe(100)
    expect(next.default_save_folder).toBeNull()
    expect(next.temp_auto_clean_days).toBe(0)
    expect(next.svg_studio_provider_override).toBeNull()
    expect(next.window_restore_bounds).toBe(false)
  })

  it('saves the reset and leaves the providers byte-for-byte', () => {
    const { store, file } = storeWith(thisComputer())
    store.mutate((config) => {
      config.theme_name = 'amoled'
      config.send_with_enter = true
    })
    const providersBefore = JSON.stringify(store.get().providers)
    const result = new SettingsBackup(store, '1.7.0').reset()
    // The two above, and this computer's default save folder (a Storage setting).
    expect(result.changed).toBe(3)
    const saved = JSON.parse(readFileSync(file, 'utf8')) as AppConfig
    expect(saved.theme_name).toBe(defaultConfig().theme_name)
    expect(saved.send_with_enter).toBe(false)
    expect(saved.default_save_folder).toBeNull()
    expect(JSON.stringify(saved.providers)).toBe(providersBefore)
  })

  it('lists the sections it restores in page order', () => {
    const sections = resetSettingsSections()
    expect(sections).toEqual(SETTINGS_SECTION_IDS.filter((id) => sections.includes(id)))
    expect(sections).toEqual(expect.arrayContaining(['general', 'appearance', 'studios', 'storage']))
    expect(sections).not.toContain('providers')
  })
})

describe('parseSettingsFile', () => {
  it('reads a file with a byte-order mark', () => {
    const text = `\uFEFF${JSON.stringify(fileWith({ theme_name: 'rose' }))}`
    expect(parseSettingsFile(text)).toMatchObject({ ok: true })
  })
})

describe('the storage domain’s settings channels', () => {
  function register(store: Store): void {
    electron.handlers.clear()
    registerStorage({ config: store, paths: { root: scratch }, appVersion: '1.7.0' } as unknown as Parameters<
      typeof registerStorage
    >[0])
  }

  async function invoke(channel: string, input?: unknown): Promise<unknown> {
    const handler = electron.handlers.get(channel)
    if (handler === undefined) throw new Error(`no handler for ${channel}`)
    return handler({ sender: {} }, input)
  }

  beforeEach(() => {
    electron.showSaveDialog.mockClear()
    electron.showOpenDialog.mockClear()
  })

  it('exports through MAIN’s save dialog, starting in the default save folder with the dated name', async () => {
    const config = thisComputer()
    config.default_save_folder = scratch
    const { store } = storeWith(config)
    register(store)
    const target = join(scratch, 'exported.json')
    electron.showSaveDialog.mockResolvedValueOnce({ canceled: false, filePath: target })
    expect(await invoke(IPC.storageExportSettings)).toEqual({ status: 'saved', fileName: 'exported.json' })
    const options = electron.showSaveDialog.mock.calls.at(-1)?.at(-1) as { defaultPath: string }
    expect(options.defaultPath).toMatch(/ai-prompt-writer-settings-\d{4}-\d{2}-\d{2}\.json$/u)
    expect(options.defaultPath.startsWith(scratch)).toBe(true)
    const written = readFileSync(target, 'utf8')
    expect(written).not.toContain('sk-here-openai')
    expect(written).not.toContain('api_key')
    expect(parseSettingsFile(written).ok).toBe(true)
  })

  it('writes nothing when the save dialog is cancelled', async () => {
    const { store } = storeWith(thisComputer())
    register(store)
    expect(await invoke(IPC.storageExportSettings)).toEqual({ status: 'cancelled', fileName: null })
  })

  it('previews, then applies on the echoed token, and returns the redacted config', async () => {
    const { store, file } = storeWith(thisComputer())
    register(store)
    const bytesBefore = readFileSync(file)
    const source = writeSettingsFile('in.json', fileWith({ theme_mode: 'light', send_with_enter: true, providers: { 'Their Proxy': { api_base_url: 'http://localhost:1' } } }))
    electron.showOpenDialog.mockResolvedValueOnce({ canceled: false, filePaths: [source] })
    const preview = (await invoke(IPC.storagePreviewSettingsImport)) as Record<string, unknown>
    expect(preview).toMatchObject({
      status: 'ready',
      fileName: 'in.json',
      appVersion: '1.6.0',
      total: 2,
      sections: [
        { section: 'appearance', count: 1 },
        { section: 'input', count: 1 }
      ],
      skippedProviders: ['Their Proxy'],
      ignored: 0,
      warnings: [],
      appearance: { theme_mode: 'light' }
    })
    expect(readFileSync(file).equals(bytesBefore)).toBe(true)
    const result = (await invoke(IPC.storageApplySettingsImport, { token: preview['token'] })) as Record<string, unknown>
    expect(result).toMatchObject({ status: 'applied', changed: 2 })
    expect(JSON.stringify(result)).not.toContain('sk-here-openai')
    expect(store.get().send_with_enter).toBe(true)
  })

  it('reports a refused file and a cancelled dialog', async () => {
    const { store } = storeWith(thisComputer())
    register(store)
    const newer = writeSettingsFile('newer.json', fileWith({}, 2))
    electron.showOpenDialog.mockResolvedValueOnce({ canceled: false, filePaths: [newer] })
    expect(await invoke(IPC.storagePreviewSettingsImport)).toEqual({ status: 'refused', reason: 'newer-version' })
    expect(await invoke(IPC.storagePreviewSettingsImport)).toEqual({ status: 'cancelled' })
    expect(await invoke(IPC.storageApplySettingsImport, { token: 'made-up' })).toEqual({ status: 'expired' })
  })

  it('resets, keeping the keys, and returns the redacted config', async () => {
    const config = thisComputer()
    config.ui_zoom = 150
    const { store } = storeWith(config)
    register(store)
    const result = (await invoke(IPC.storageResetSettings)) as { changed: number; config: Record<string, unknown> }
    expect(result.changed).toBeGreaterThanOrEqual(1)
    expect(result.config['ui_zoom']).toBe(100)
    expect(JSON.stringify(result)).not.toContain('sk-here-openai')
    expect(store.get().providers['OpenAI']!.api_key).toBe('sk-here-openai')
    expect(existsSync(join(scratch, 'config.json'))).toBe(true)
  })
})
