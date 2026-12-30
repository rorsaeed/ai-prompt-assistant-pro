import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { ConfigStore } from '../../src/main/config-store'
import {
  BUILT_IN_PROVIDERS,
  EXCLUDED_PROVIDERS,
  DEFAULT_THEME_NAME,
  configSchema,
  defaultConfig,
  providerLabel,
  redactConfig,
} from '@shared/config'
import type { AppPaths } from '../../src/main/paths'

function makePaths(root: string): AppPaths {
  return {
    root,
    dataDir: root,
    tempImagesDir: join(root, 'temp_images'),
    tempVideosDir: join(root, 'temp_videos'),
    mediaToolsDir: join(root, 'media_tools'),
    appSupportDir: join(root, 'support'),
    databaseFile: join(root, 'conversations.db'),
    configFile: join(root, 'config.json'),
    systemPromptsFile: join(root, 'system_prompts.json'),
    systemPromptUsageFile: join(root, 'system_prompt_usage.json'),
    promptFavoritesFile: join(root, 'prompt_favorites.json')
  }
}

let root: string

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'apa-config-'))
})

afterEach(() => {
  rmSync(root, { recursive: true, force: true })
})

describe('default config', () => {
  it('matches Config.defaultConfig()', () => {
    const config = defaultConfig()
    expect(config.api_provider).toBe('Free')
    expect(config.last_system_prompt_name).toBe('Default Image-to-Prompt')
    expect(config.theme_mode).toBe('system')
    // a new install starts on the design's own colours.
    expect(config.theme_name).toBe('signature')
    expect(DEFAULT_THEME_NAME).toBe('signature')
    expect(config.design_style).toBe('signal')
    // the interface starts at its drawn size.
    expect(config.ui_zoom).toBe(100)
    expect(config.auto_system_prompt).toBe(true)
    expect(config.generation_output_type).toBe('video')
    expect(config.send_with_enter).toBe(false)
    expect(config.history_panel_visible).toBe(true)
    expect(config.history_panel_width).toBe(300)
    expect(config.settings_sidebar_collapsed).toBe(false)
    expect(config.settings_sidebar_width).toBe(380)
    expect(config.history_density).toBe('comfortable')
    expect(config.history_view_mode).toBe('folders')
  })

  it('keeps the exact base URLs the Dart defaults declare', () => {
    const { providers } = defaultConfig()
    expect(providers['Free']?.api_base_url).toBe('https://text.pollinations.ai/openai')
    expect(providers['Free']?.free_route).toBe('pollinations')
    expect(providers['Ollama']?.api_base_url).toBe('http://localhost:11434')
    expect(providers['Ollama']?.keep_alive).toBe(-1)
    expect(providers['LM Studio']?.api_base_url).toBe('http://localhost:1234')
    expect(providers['Koboldcpp']?.api_base_url).toBe('http://localhost:5001')
    expect(providers['Google']?.api_base_url).toBe(
      'https://generativelanguage.googleapis.com'
    )
    expect(providers['Vertex AI']?.api_base_url).toBe(
      'https://us-central1-aiplatform.googleapis.com/v1/projects/YOUR_PROJECT_ID/locations/us-central1'
    )
    expect(providers['OpenAI']?.api_base_url).toBe('https://api.openai.com')
    expect(providers['Anthropic']?.api_base_url).toBe('https://api.anthropic.com')
    expect(providers['Mistral']?.api_base_url).toBe('https://api.mistral.ai')
    expect(providers['OpenRouter']?.api_base_url).toBe('https://openrouter.ai/api')
    expect(providers['Groq']?.api_base_url).toBe('https://api.groq.com/openai')
    expect(providers['Together']?.api_base_url).toBe('https://api.together.xyz')
    expect(providers['SwiftRouter']?.api_base_url).toBe('https://api.swiftrouter.com')
    expect(providers['NVIDIA']?.api_base_url).toBe('https://integrate.api.nvidia.com')
    // the eighteenth, which the Dart does not have.
    expect(providers['MiniMax']?.api_base_url).toBe('https://api.minimax.io')
  })

  /**
   * The Local Enhancer is on. The old assertion — that it was
   * built-in-absent and excluded — is now false, so it is rewritten to prove
   * the new reality rather than deleted: the provider is offered, at the
   * position `ConfigProvider._builtInProviders` puts the Dart's `Wan2GP`, under
   * the id It gave it.
   */
  it('offers the Local Enhancer as the second built-in, with its entry', () => {
    expect(defaultConfig().providers['local_enhancer']).toBeDefined()
    expect(BUILT_IN_PROVIDERS).toContain('local_enhancer')
    expect(BUILT_IN_PROVIDERS[1]).toBe('local_enhancer')
    expect(EXCLUDED_PROVIDERS).not.toContain('local_enhancer')
    expect(EXCLUDED_PROVIDERS).toHaveLength(0)
  })
})

describe('ConfigStore', () => {
  it('writes a default config file on first launch', () => {
    const paths = makePaths(root)
    const store = new ConfigStore(paths)
    expect(store.get().api_provider).toBe('Free')
    const onDisk: unknown = JSON.parse(readFileSync(paths.configFile, 'utf8'))
    expect(configSchema.parse(onDisk).api_provider).toBe('Free')
  })

  // The file that holds every key and setting is replaced
  // whole, by a rename, never rewritten in place.
  it('saves through a sibling temp file and leaves none behind', () => {
    const paths = makePaths(root)
    const store = new ConfigStore(paths)
    store.get().api_provider = 'Ollama'
    store.save()

    expect(readdirSync(root).filter((name) => name.startsWith('config'))).toEqual(['config.json'])
    const onDisk: unknown = JSON.parse(readFileSync(paths.configFile, 'utf8'))
    expect(configSchema.parse(onDisk).api_provider).toBe('Ollama')
    // Byte-for-byte what was written before: two-space JSON with no trailing newline.
    expect(readFileSync(paths.configFile, 'utf8')).toBe(JSON.stringify(store.get(), null, 2))
  })

  it('leaves config.json untouched when the new contents cannot be written', () => {
    const paths = makePaths(root)
    const store = new ConfigStore(paths)
    const before = readFileSync(paths.configFile, 'utf8')
    // A directory where the temp file goes: the write fails before anything is renamed.
    mkdirSync(`${paths.configFile}.tmp`)

    store.get().api_provider = 'Ollama'
    expect(() => store.save()).toThrow()
    expect(readFileSync(paths.configFile, 'utf8')).toBe(before)
  })

  it('a save replaces a stale temp file left by an interrupted run', () => {
    const paths = makePaths(root)
    const store = new ConfigStore(paths)
    writeFileSync(`${paths.configFile}.tmp`, '{"half": ', 'utf8')

    store.get().api_provider = 'Groq'
    store.save()

    expect(readdirSync(root).filter((name) => name.startsWith('config'))).toEqual(['config.json'])
    expect(configSchema.parse(JSON.parse(readFileSync(paths.configFile, 'utf8'))).api_provider).toBe(
      'Groq'
    )
  })

  it('resets to defaults when the file is corrupt', () => {
    const paths = makePaths(root)
    writeFileSync(paths.configFile, '{not json', 'utf8')
    const store = new ConfigStore(paths)
    expect(store.get().api_provider).toBe('Free')
  })

  // ── the BOM class, and the config that must never be destroyed ──

  /**
   * The worst instance of the BOM class. Node's `readFile(file, 'utf8')` keeps
   * a leading U+FEFF where Dart's `File.readAsString()` drops it, so
   * `JSON.parse` threw on the mark alone, the `catch` reset the config to
   * defaults, and the write-back destroyed every API key and setting.
   * PowerShell 5.1's `Set-Content` emits a BOM by default, so this was
   * reachable without anything going wrong.
   */
  it('a BOM-prefixed config.json still loads, keys and all', () => {
    const paths = makePaths(root)
    const base = defaultConfig()
    base.api_provider = 'Groq'
    base.providers['Groq']!.api_key = 'gsk-secret'
    base.providers['Google']!.api_key = 'goog-secret'
    writeFileSync(paths.configFile, `\uFEFF${JSON.stringify(base, null, 2)}`, 'utf8')

    const store = new ConfigStore(paths)
    expect(store.get().api_provider).toBe('Groq')
    expect(store.get().providers['Groq']?.api_key).toBe('gsk-secret')
    expect(store.get().providers['Google']?.api_key).toBe('goog-secret')
  })

  /**
   * A config that merely failed to *parse* is data the user cannot get back if
   * it is overwritten. It is copied and left alone; defaults are in-memory only.
   */
  it('an unreadable config.json is left on disk, not overwritten', () => {
    const paths = makePaths(root)
    const original = '{"api_provider": "Groq", "providers": {  <- truncated by a crash'
    writeFileSync(paths.configFile, original, 'utf8')

    const store = new ConfigStore(paths)
    expect(store.get().api_provider).toBe('Free')
    expect(readFileSync(paths.configFile, 'utf8')).toBe(original)

    const backups = readdirSync(root).filter((name) => name.includes('.corrupt-'))
    expect(backups).toHaveLength(1)
    expect(readFileSync(join(root, backups[0]!), 'utf8')).toBe(original)
  })

  it('a config that parses but fails the schema is preserved too', () => {
    const paths = makePaths(root)
    const original = JSON.stringify({ api_provider: 42, providers: 'not a map' })
    writeFileSync(paths.configFile, original, 'utf8')

    const store = new ConfigStore(paths)
    expect(store.get().api_provider).toBe('Free')
    expect(readFileSync(paths.configFile, 'utf8')).toBe(original)
    expect(readdirSync(root).filter((name) => name.includes('.corrupt-'))).toHaveLength(1)
  })

  it('adds providers introduced after the file was written', () => {
    const paths = makePaths(root)
    writeFileSync(
      paths.configFile,
      JSON.stringify({
        api_provider: 'Ollama',
        providers: { Ollama: { api_base_url: 'http://localhost:11434', selected_models: [] } }
      }),
      'utf8'
    )
    const store = new ConfigStore(paths)
    expect(store.get().providers['Groq']).toBeDefined()
    expect(store.get().providers['Ollama']?.api_base_url).toBe('http://localhost:11434')
  })

  it('migrates the legacy root-level google key onto the Google provider', () => {
    const paths = makePaths(root)
    const base = defaultConfig()
    base.google_api_key = 'legacy-key'
    writeFileSync(paths.configFile, JSON.stringify(base), 'utf8')
    const store = new ConfigStore(paths)
    expect(store.get().providers['Google']?.api_key).toBe('legacy-key')
  })

  it('falls back to every provider when the visible list is empty', () => {
    const store = new ConfigStore(makePaths(root))
    store.mutate((config) => {
      config.visible_providers = []
    })
    expect(store.visibleProviders()).toEqual(BUILT_IN_PROVIDERS)
  })

  it('drops stale names from the persisted visible list', () => {
    const store = new ConfigStore(makePaths(root))
    store.mutate((config) => {
      config.visible_providers = ['Groq', 'DeletedCustomProvider']
    })
    expect(store.visibleProviders()).toEqual(['Groq'])
  })
})

describe('redactConfig', () => {
  it('never lets an API key cross the bridge', () => {
    const config = defaultConfig()
    config.google_api_key = 'secret'
    config.providers['OpenAI']!.api_key = 'sk-secret'
    const redacted = redactConfig(config)

    expect(JSON.stringify(redacted)).not.toContain('sk-secret')
    expect(JSON.stringify(redacted)).not.toContain('secret')
    expect(redacted.providers['OpenAI']?.has_api_key).toBe(true)
    expect(redacted.providers['Groq']?.has_api_key).toBe(false)
    expect(redacted.has_google_api_key).toBe(true)
  })

})

describe('providerLabel', () => {
  it('renames only the Local Enhancer', () => {
    expect(providerLabel('local_enhancer')).toBe('Built-in AI · Text')
    expect(providerLabel('Free')).toBe('Free')
    expect(providerLabel('OpenAI')).toBe('OpenAI')
  })
})
