import { z } from 'zod'

import {
  defaultRequestTimeouts,
  requestTimeoutSecondsSchema,
} from './request-limits'
import { BUILT_IN_AI_NAME } from './built-in-ai'

import { UI_ZOOM_DEFAULT, UI_ZOOM_MAX, UI_ZOOM_MIN } from './ui-zoom'

/**
 * Every JSON key matches the Dart `@JsonKey`
 * name byte-for-byte so an existing `config.json` keeps working.
 *
 * The Local Enhancer (the llama.cpp server MAIN supervises) is stored under
 * `local_enhancer` with `local_enhancer_*` keys. The Flutter app
 * wrote it as `Wan2GP` with `wan2gp_*` keys, a name that belongs to another
 * program; `renameLegacyLocalEnhancer` moves such a file on load, so an
 * imported Flutter config keeps every setting.
 */

/** The Local Enhancer's provider id. */
export const LOCAL_ENHANCER_PROVIDER_ID = 'local_enhancer'

export { BUILT_IN_AI_NAME } from './built-in-ai'

/** Its name everywhere a user reads it ("Local Enhancer" before). */
export const LOCAL_ENHANCER_LABEL = `${BUILT_IN_AI_NAME} · Text`

/** The name it had, still understood where a person or a model may type it. */
export const LEGACY_LOCAL_ENHANCER_LABEL = 'Local Enhancer'

/** The program it runs, named on its card beside the name. */
export const LOCAL_ENHANCER_POWERED_BY = 'llama.cpp'

export const providerConfigSchema = z.object({
  api_base_url: z.string(),
  api_key: z.string().nullish(),
  selected_models: z.array(z.string()).default([]),
  keep_alive: z.number().nullish(),
  unload_after_response: z.boolean().nullish(),
  local_enhancer_model_no: z.number().nullish(),
  local_enhancer_backend: z.string().nullish(),
  local_enhancer_auto_unload: z.boolean().nullish(),
  local_enhancer_mode: z.string().nullish(),
  local_enhancer_max_new_tokens: z.number().nullish(),
  local_enhancer_video_fps: z.number().nullish(),
  local_enhancer_temperature: z.number().nullish(),
  local_enhancer_top_p: z.number().nullish(),
  local_enhancer_seed: z.number().nullish(),
  local_enhancer_thinking: z.boolean().nullish(),
  llama_cpp_build: z.string().nullish(),
  /** Built-in AI · Text's llama.cpp backend (`cuda`, `vulkan`, `cpu`); absent or null means detected. */
  llama_cpp_backend: z.string().nullish(),
  /**
   * The folders of GGUF files the user added for Built-in AI · Text, read in place and never written.
   * Written only by MAIN, from its own folder dialog; removed one by one through `localEnhancer:removeOwnFolder`.
   */
  local_enhancer_own_folders: z.array(z.string()).nullish(),
  /** Whether LM Studio's model folder is read for GGUF files; absent or null means on. */
  local_enhancer_lmstudio_files: z.boolean().nullish(),

  local_enhancer_storage_mode: z.string().nullish(),
  local_enhancer_custom_path: z.string().nullish(),
  free_route: z.string().nullish(),
  google_thinking_level: z.string().nullish(),
  google_search_grounding: z.boolean().nullish(),
  google_safety_off: z.boolean().nullish(),

  /**
   * Unsloth Studio: whether its own server-side tools (web search, code execution) may run.
   * Every request through Unsloth says so in `enable_tools`; anything but `true` sends `false`, so the
   * server's own default (on) never decides. Switched on only after the user confirms it.
   */
  unsloth_server_tools: z.boolean().nullish()
})

export type ProviderConfig = z.infer<typeof providerConfigSchema>

export const customProviderEntrySchema = z.object({
  display_name: z.string(),
  color: z.number().default(0xff6366f1)
})

/**
 * The two structural visual identities the renderer can wear. The
 * first entry is the default for an installation that has never chosen one.
 */
export const DESIGN_STYLES = ['signal', 'workbench'] as const

export type DesignStyle = (typeof DESIGN_STYLES)[number]

export const DEFAULT_DESIGN_STYLE: DesignStyle = 'signal'

/**
 * The skins: a look that wears one structural design's layout, glyphs
 * and arrangement and brings its own colours, type and surfaces. `stitch` is
 * the look ported from Flutter, restored over Signal.
 */
export const DESIGN_SKINS = ['stitch'] as const

export type DesignSkin = (typeof DESIGN_SKINS)[number]

/** The structural design each skin is built on. */
export const SKIN_BASE_DESIGN: Readonly<Record<DesignSkin, DesignStyle>> = {
  stitch: 'signal'
}

/**
 * Everything the user can pick as `design_style`: the two designs, then the
 * skins. Layout, CSS, glyphs and `useDesign` see only the structural design
 * (`structuralDesignOf`); the colour resolver and the pickers see the choice.
 */
export const DESIGN_CHOICES = [...DESIGN_STYLES, ...DESIGN_SKINS] as const

export type DesignChoice = (typeof DESIGN_CHOICES)[number]

export function isDesignSkin(choice: DesignChoice): choice is DesignSkin {
  return (DESIGN_SKINS as readonly string[]).includes(choice)
}

/** The design whose layout and arrangement a choice wears. */
export function structuralDesignOf(choice: DesignChoice): DesignStyle {
  return isDesignSkin(choice) ? SKIN_BASE_DESIGN[choice] : choice
}

/** The skin a choice wears, or null for a plain design. */
export function skinOf(choice: DesignChoice): DesignSkin | null {
  return isDesignSkin(choice) ? choice : null
}

/**
 * A stored value outside the known choices (a hand-edited file, or a file
 * written by a later build with another design) falls back to the default
 * rather than failing the whole parse, which would put the installation on
 * defaults for the session. A build without skins reads `stitch` as Signal,
 * the design it is built on.
 */
export const designStyleSchema = z.enum(DESIGN_CHOICES).catch(DEFAULT_DESIGN_STYLE)

/**
 * The theme a new installation starts on: each design's own
 * colours. It is also what an unknown stored `theme_name` reads as.
 */
export const DEFAULT_THEME_NAME = 'signature'

/**
 * The `theme_name` of the custom theme: each design's own surfaces under an
 * accent drawn from `custom_accent_color`. Not one of the eleven presets: with no valid
 * colour stored it paints as `signature`, like any other unknown name.
 */
export const CUSTOM_THEME_NAME = 'custom'

/** What `custom_accent_color` holds once a colour is picked: `#rrggbb`, lower case. */
export const CUSTOM_ACCENT_PATTERN = /^#[0-9a-f]{6}$/

export function isCustomAccentColor(value: string): boolean {
  return CUSTOM_ACCENT_PATTERN.test(value)
}

/**
 * The tab the app opens on: `home`, as it always did, or `last`, the tab route
 * recorded in `last_tab_route` (`src/shared/startup-route.ts` decides).
 */
export const STARTUP_TABS = ['home', 'last'] as const
export type StartupTab = (typeof STARTUP_TABS)[number]

/**
 * How old a temporary file may grow before MAIN deletes it on its own, in days.
 * `0` is never, as it always was. The folders are exactly those "Delete Temporary Files" empties.
 */
export const TEMP_AUTO_CLEAN_DAYS = [0, 1, 7, 30] as const
export type TempAutoCleanDays = (typeof TEMP_AUTO_CLEAN_DAYS)[number]
export const tempAutoCleanDaysSchema = z.union([z.literal(0), z.literal(1), z.literal(7), z.literal(30)])

/**
 * The main window's normal (not maximized) bounds and whether it was maximized.
 * MAIN alone writes it, while `window_restore_bounds` is on; `src/main/window-state.ts` decides
 * at launch whether it is still usable.
 */
export const windowBoundsSchema = z.object({
  x: z.number().int(),
  y: z.number().int(),
  width: z.number().int(),
  height: z.number().int(),
  maximized: z.boolean()
})
export type WindowBounds = z.infer<typeof windowBoundsSchema>

/**
 * The provider and model SVG Studio or Bulk Analysis uses instead of the chat's:
 * `svg_studio_provider_override` and `bulk_analysis_provider_override`. `null` follows the chat
 * provider, as both always did; one whose provider is no longer shown falls back to it.
 */
export const studioProviderOverrideSchema = z.object({
  provider: z.string().min(1),
  model: z.string().min(1)
})
export type StudioProviderOverride = z.infer<typeof studioProviderOverrideSchema>

export const configSchema = z.object({
  api_provider: z.string().default('Ollama'),
  google_api_key: z.string().nullish(),
  last_system_prompt_name: z.string().nullish(),
  theme_mode: z.string().default('system'),
  theme_name: z.string().default(DEFAULT_THEME_NAME),
  design_style: designStyleSchema,
  /**
   * The custom theme's colour: `''` until one is picked, then `#rrggbb`. A value
   * that is not a string reads as `''` rather than failing the whole parse.
   */
  custom_accent_color: z.string().catch(''),
  /**
   * The interface size: the whole window's zoom, as a whole percentage between
   * `UI_ZOOM_MIN` and `UI_ZOOM_MAX`. A missing or out-of-range value reads as 100 rather
   * than failing the whole parse.
   */
  ui_zoom: z.number().int().min(UI_ZOOM_MIN).max(UI_ZOOM_MAX).catch(UI_ZOOM_DEFAULT),

  /**
   * The tab the app opens on. Anything else reads as `home`, the tab it always
   * opened on.
   */
  startup_tab: z.enum(STARTUP_TABS).catch('home'),
  /**
   * The tab route the user was on last, written by the renderer as they move
   * between tabs. Only a route of `APP_TAB_ROUTES` is ever honoured; anything that is not a
   * string reads as `null`.
   */
  last_tab_route: z.string().nullable().catch(null),
  /**
   * `false` maximizes the window at every launch; `true`
   * reopens it where `window_bounds` says. Not a boolean reads as `false`.
   */
  window_restore_bounds: z.boolean().catch(false),
  /** The saved window place; MAIN's alone. A bad value reads as `null`. */
  window_bounds: windowBoundsSchema.nullable().catch(null),

  /** SVG Studio's and Bulk Analysis's own provider; `null` follows the chat's. */
  svg_studio_provider_override: studioProviderOverrideSchema.nullable().catch(null),
  bulk_analysis_provider_override: studioProviderOverrideSchema.nullable().catch(null),
  /**
   * Delete temporary files older than this many days, at launch and once a day.
   * `0` (and anything that is not 0, 1, 7 or 30) is never, as always.
   */
  temp_auto_clean_days: tempAutoCleanDaysSchema.catch(0),
  /**
   * The folder every save dialog starts in, chosen through MAIN's own folder
   * dialog. `null` (and an empty or non-string value) leaves the dialogs as they always were: a
   * suggested name and no folder. A folder that no longer exists is ignored, not cleared.
   */
  default_save_folder: z.string().min(1).nullable().catch(null),
  /**
   * One Windows notification when long work finishes while the window is in the
   * background. Off (and anything that is not a boolean) shows none, as always.
   */
  notify_when_done: z.boolean().catch(false),
  /** The notification plays the system sound. Off is silent. */
  notify_sound: z.boolean().catch(false),
  /**
   * The chat, image, video and SVG request timeouts, whole seconds each. `null`
   * (and a value that is not a whole number inside its range) is the ported constant; a bad
   * object reads as all four `null`. MAIN reads it as each request starts.
   */
  request_timeout_seconds: requestTimeoutSecondsSchema.catch(() => defaultRequestTimeouts()),

  auto_system_prompt: z.boolean().default(true),
  generation_output_type: z.string().default('video'),
  local_enhancer_last_setup_app_version: z.string().nullish(),
  visible_providers: z.array(z.string()).nullish(),
  custom_providers: z.record(z.string(), customProviderEntrySchema).nullish(),

  history_panel_visible: z.boolean().default(true),
  history_panel_width: z.number().default(300),
  settings_sidebar_collapsed: z.boolean().default(false),
  settings_sidebar_width: z.number().default(380),
  /**
   * The navigation's rail form: `true` draws the nav as
   * its icon rail, `false` as the full labelled pane. A narrow window forces the rail without
   * changing this value.
   */
  nav_pane_collapsed: z.boolean().default(false),
  expanded_settings_sections: z.array(z.string()).nullish(),
  history_density: z.string().default('comfortable'),
  history_view_mode: z.string().default('folders'),
  send_with_enter: z.boolean().default(false),
  providers: z.record(z.string(), providerConfigSchema).default({})
})

export type AppConfig = z.infer<typeof configSchema>

/**
 * OmniRoute's default gateway origin. It is a local AI
 * gateway, so the default points at localhost and the API key is optional.
 */
export const OMNIROUTE_DEFAULT_BASE_URL = 'http://localhost:20128'

/**
 * Unsloth Studio: a local server for GGUF models (llama-server underneath) with an
 * OpenAI-compatible API under `/v1` and an optional `sk-unsloth-…` key. Appended last to the
 * built-ins so no existing provider moves in the picker.
 */
export const UNSLOTH_PROVIDER_ID = 'Unsloth'

/** `unsloth run`'s and Studio's default port, 8888, on this machine. */
export const UNSLOTH_DEFAULT_BASE_URL = 'http://localhost:8888'

/**
 * MiniMax: its `config.json` entry and picker name, and the host its API reference names
 * for both its OpenAI-compatible chat and its video API.
 */
export const MINIMAX_PROVIDER_ID = 'MiniMax'
export const MINIMAX_DEFAULT_BASE_URL = 'https://api.minimax.io'

function pc(base: string, extra: Partial<ProviderConfig> = {}): ProviderConfig {
  return providerConfigSchema.parse({
    api_base_url: base,
    selected_models: [],
    ...extra
  })
}

/**
 * Port of `Config.defaultConfig`, including the Local
 * Enhancer's entry, whose defaults are the Dart's `Wan2GP` entry's under the
 * names.
 */
export function defaultConfig(): AppConfig {
  return configSchema.parse({
    api_provider: 'Free',
    google_api_key: null,
    last_system_prompt_name: 'Default Image-to-Prompt',
    providers: {
      Free: pc(POLLINATIONS_ROUTE.baseUrl, { free_route: POLLINATIONS_ROUTE.id }),
      [LOCAL_ENHANCER_PROVIDER_ID]: pc('http://127.0.0.1:7860', {
        local_enhancer_model_no: 3,
        local_enhancer_backend: 'gguf',
        local_enhancer_auto_unload: false,
        local_enhancer_mode: 'T2V',
        local_enhancer_max_new_tokens: 1024,
        local_enhancer_temperature: 0.6,
        local_enhancer_top_p: 0.9,
        local_enhancer_seed: -1
      }),
      Ollama: pc('http://localhost:11434', { keep_alive: -1 }),
      'LM Studio': pc('http://localhost:1234', { unload_after_response: false }),
      Koboldcpp: pc('http://localhost:5001'),
      Google: pc('https://generativelanguage.googleapis.com'),
      'Vertex AI': pc(
        'https://us-central1-aiplatform.googleapis.com/v1/projects/YOUR_PROJECT_ID/locations/us-central1'
      ),
      OpenAI: pc('https://api.openai.com'),
      Anthropic: pc('https://api.anthropic.com'),
      Mistral: pc('https://api.mistral.ai'),
      OpenRouter: pc('https://openrouter.ai/api'),
      Groq: pc('https://api.groq.com/openai'),
      Together: pc('https://api.together.xyz'),
      SwiftRouter: pc('https://api.swiftrouter.com'),
      NVIDIA: pc('https://integrate.api.nvidia.com'),
      OmniRoute: pc(OMNIROUTE_DEFAULT_BASE_URL),
      [UNSLOTH_PROVIDER_ID]: pc(UNSLOTH_DEFAULT_BASE_URL, { unload_after_response: false, unsloth_server_tools: false }),
      // The eighteenth built-in, the app's own (no Dart counterpart). Chat speaks its
      // OpenAI-compatible API; video goes through `VideoGenerationService` ('minimax').
      [MINIMAX_PROVIDER_ID]: pc(MINIMAX_DEFAULT_BASE_URL)
    }
  })
}

/**
 * Built-in provider ids, in the order `ConfigProvider._builtInProviders`
 * declares them. The Local Enhancer sits second,
 * exactly where the Dart puts its `Wan2GP`, so the picker order matches an
 * existing install. MiniMax, which the Dart does not have, is last.
 */
export const BUILT_IN_PROVIDERS: readonly string[] = [
  'Free',
  LOCAL_ENHANCER_PROVIDER_ID,
  'Ollama',
  'LM Studio',
  'Koboldcpp',
  'Google',
  'Vertex AI',
  'OpenAI',
  'Anthropic',
  'Mistral',
  'OpenRouter',
  'Groq',
  'Together',
  'SwiftRouter',
  'NVIDIA',
  'OmniRoute',
  UNSLOTH_PROVIDER_ID,
  MINIMAX_PROVIDER_ID
]

/**
 * Provider ids that must never reach a picker. Empty; kept as the single seam a future exclusion would go through, and
 * still honoured by `visibleProviders` and `ConfigStore.ensureAllProviders`.
 */
export const EXCLUDED_PROVIDERS: readonly string[] = []

/** A route of the Free provider: its stored id, its label and the relay it talks to. */
export interface FreeRoute {
  readonly id: string
  readonly label: string
  readonly baseUrl: string
}

const POLLINATIONS_ROUTE: FreeRoute = {
  id: 'pollinations',
  label: 'Pollinations',
  baseUrl: 'https://text.pollinations.ai/openai'
}

/**
 * Free-provider routes. One is left.space relay (`groq`, `ollama`, `nvidia`, `gemini`), which
 * now answers every anonymous chat request with 402.
 */
export const FREE_ROUTES: readonly FreeRoute[] = [POLLINATIONS_ROUTE]

/** The route with this id, or the default for a removed, unknown or missing one. */
export function resolveFreeRoute(route: string | null | undefined): FreeRoute {
  return FREE_ROUTES.find((candidate) => candidate.id === route) ?? POLLINATIONS_ROUTE
}

/**
 * Display name for a provider id. A CLI engine
 * is named by its row in the engine table.
 *
 * Given the config's `custom_providers`, a custom provider is named by its `display_name`,
 * which the user can edit while its id stays; a blank one falls back to the id.
 * Until a provider is renamed the two are the same, as `addCustomProvider` stores them.
 */
export function providerLabel(
  provider: string,
  customProviders?: Readonly<Record<string, { display_name: string }>> | null
): string {
  if (provider === LOCAL_ENHANCER_PROVIDER_ID) return LOCAL_ENHANCER_LABEL
  const custom = customProviders?.[provider]?.display_name.trim()
  if (custom !== undefined && custom.length > 0) return custom
  return provider
}

/**
 * Every provider id the app knows: the built-ins, the CLI engines and the custom
 * providers. MAIN and the renderer both read it from here.
 */
export function providerUniverse(customNames: readonly string[]): string[] {
  return [...new Set([...BUILT_IN_PROVIDERS, ...customNames])]
}

/**
 * What a picker shows when no `visible_providers` list is persisted: the
 * built-ins and the custom providers. A CLI engine is never in it.
 */
export function defaultVisibleProviders(customNames: readonly string[]): string[] {
  return providerUniverse(customNames)
}

/**
 * `ConfigProvider.visibleProviders`, shared by
 * MAIN's `ConfigStore` and the renderer's store so both agree: a null or empty
 * list is the default set, otherwise the persisted names the app knows. A CLI
 * engine shows only when its id is literally persisted.
 */
export function visibleProviderIds(
  persisted: readonly string[] | null | undefined,
  customNames: readonly string[]
): string[] {
  const defaults = defaultVisibleProviders(customNames).filter((name) => !EXCLUDED_PROVIDERS.includes(name))
  if (!persisted || persisted.length === 0) return defaults
  const known = new Set(providerUniverse(customNames))
  const filtered = persisted.filter((name) => known.has(name) && !EXCLUDED_PROVIDERS.includes(name))
  return filtered.length > 0 ? filtered : defaults
}

/**
 * Redacted config for the renderer. API keys never cross
 * the bridge — the renderer sees whether a key is set, never its value.
 */
export type RedactedProviderConfig = Omit<ProviderConfig, 'api_key'> & {
  has_api_key: boolean
}

export type RedactedConfig = Omit<AppConfig, 'providers' | 'google_api_key'> & {
  providers: Record<string, RedactedProviderConfig>
  has_google_api_key: boolean
}

export function redactConfig(config: AppConfig): RedactedConfig {
  const providers: Record<string, RedactedProviderConfig> = {}
  for (const [name, provider] of Object.entries(config.providers)) {
    const { api_key: apiKey, ...rest } = provider
    providers[name] = { ...rest, has_api_key: !!apiKey && apiKey.length > 0 }
  }
  const { providers: _p, google_api_key: googleKey, ...rest } = config
  return {
    ...rest,
    providers,
    has_google_api_key: !!googleKey && googleKey.length > 0,
  }
}

