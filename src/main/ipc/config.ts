import { app, BrowserWindow, nativeTheme, screen } from 'electron'
import { dirname } from 'node:path'
import { z } from 'zod'
import {
  BUILT_IN_PROVIDERS,
  providerConfigSchema,
  providerLabel,
  providerUniverse,
  redactConfig,
  resolveFreeRoute,
  type AppConfig,
  LOCAL_ENHANCER_PROVIDER_ID,
  UNSLOTH_PROVIDER_ID
} from '@shared/config'
import {
  IPC,
  configPatchSchema,
  redactedConfigLikeSchema,
  setProviderApiKeySchema
} from '@shared/ipc'
import { customProviderNameProblem } from '@shared/custom-providers'
import { DEFAULT_LOCAL_ENHANCER_STORAGE_MODE, pinnedLlamaCppBuild, resolveLocalEnhancerStorageRoot } from '@shared/local-enhancer'
import { isLocalEnhancerOwnFileId } from '@shared/local-enhancer-own-files'
import { REQUEST_TIMEOUT_KINDS } from '@shared/request-limits'
import { localEnhancerModelProblem } from '../local-enhancer-models'
import { LOCAL_ENHANCER_DOWNLOADING_REFUSAL, localEnhancerModelDownloading, localEnhancerStorageRootProblem } from './local-enhancer'
import type { IpcContext } from './context'
import { handle, voidSchema } from './handle'
import { syncUiZoom } from '../ui-zoom'
import { syncWindowBackground } from '../window-background'

/**
 * Tells every window the config changed, and brings what MAIN itself paints or sizes in
 * step with it. Exported for the one change that starts in MAIN: the interface size
 * moved by Ctrl + wheel or a zoom chord.
 */
export function broadcastConfig(config: AppConfig): void {
  const redacted = redactedConfigLikeSchema.parse(redactConfig(config))
  for (const win of BrowserWindow.getAllWindows()) {
    win.webContents.send(IPC.configChanged, redacted)
    // What a resize uncovers before the renderer repaints is the
    // current design's app surface, not the one the window was created with.
    syncWindowBackground(win, config, nativeTheme.shouldUseDarkColors)
    // The window's zoom is the stored interface size.
    syncUiZoom(win, config.ui_zoom, screen)
  }
}
/**
 * The storage root a patch would move the Local Enhancer and sd.cpp to, resolved as the Local Enhancer's
 * `applySettings` resolves it (null: the default root).
 */
function storageRootAfter(ctx: IpcContext, next: { readonly storageMode?: string; readonly customPath?: string }): string | null {
  const provider = ctx.config.get().providers[LOCAL_ENHANCER_PROVIDER_ID]
  return resolveLocalEnhancerStorageRoot(
    next.storageMode ?? provider?.local_enhancer_storage_mode ?? DEFAULT_LOCAL_ENHANCER_STORAGE_MODE,
    next.customPath ?? provider?.local_enhancer_custom_path ?? '',
    dirname(app.getPath('exe'))
  )
}

export function registerConfig(ctx: IpcContext): void {
  handle(IPC.configGet, voidSchema, redactedConfigLikeSchema, () =>
    redactConfig(ctx.config.get())
  )

  handle(IPC.configPatch, configPatchSchema, redactedConfigLikeSchema, async (patch) => {
    if (patch.updateCustomProvider !== undefined) {
      const problem = customProviderUpdateProblem(ctx.config.get(), patch.updateCustomProvider)
      if (problem !== null) throw new Error(problem)
    }
    // The schema takes any id of the catalogue's shape; only one the catalogue in use lists is stored.
    // An own file's id is checked only when it is a new choice. The settings dialog's Save sends the stored
    // choice back with every other field, and a file that is gone for now (a drive unplugged, its folder removed, LM
    // Studio switched off, no walk yet this launch) must not make every Save fail: it is said to be gone where it loads.
    const keepsOwnChoice =
      patch.localEnhancer?.modelId !== undefined &&
      isLocalEnhancerOwnFileId(patch.localEnhancer.modelId) &&
      ctx.config.providerConfig(LOCAL_ENHANCER_PROVIDER_ID).selected_models[0] === patch.localEnhancer.modelId
    if (patch.localEnhancer?.modelId !== undefined && !keepsOwnChoice) {
      const problem = localEnhancerModelProblem(patch.localEnhancer.modelId)
      if (problem !== null) throw new Error(problem)
    }
    const movesRoot = patch.localEnhancer?.storageMode !== undefined || patch.localEnhancer?.customPath !== undefined
    // Nor under Built-in AI · Text's model list, while it downloads, a model waits, or one is deleted.
    if (movesRoot && localEnhancerModelDownloading(ctx.localEnhancer)) throw new Error(LOCAL_ENHANCER_DOWNLOADING_REFUSAL)
    // Nor onto, into or around a folder of the user's own files, or LM Studio's. The one check that reads
    // the disk, so only a patch that moves the root waits for it; every other patch is applied at once, as before.
    if (movesRoot) {
      const problem = await localEnhancerStorageRootProblem(ctx, storageRootAfter(ctx, patch.localEnhancer ?? {}))
      if (problem !== null) throw new Error(problem)
    }
    const next = ctx.config.mutate((config) => applyConfigPatch(ctx, config, patch))
    broadcastConfig(next)
    return redactConfig(next)
  })

  handle(
    IPC.configSetProviderApiKey,
    setProviderApiKeySchema,
    redactedConfigLikeSchema,
    ({ provider, key }) => {
      const trimmed = key === null ? null : key.trim()
      const next = ctx.config.mutate((config) => {
        const target = config.providers[provider]
        if (target) target.api_key = trimmed
        // ConfigProvider.updateProviderApiKey keeps the legacy Google field in
        // sync.
        if (provider === 'Google') config.google_api_key = trimmed
      })
      broadcastConfig(next)
      return redactConfig(next)
    }
  )
}

/**
 * Why a custom provider's edit is refused, or null. Checked before anything is
 * applied, so a refusal leaves no half-applied patch. Only an existing custom provider can be
 * edited (a built-in or a CLI engine is not in `custom_providers`), and its new name follows the
 * same rules as the renderer's form.
 */
export function customProviderUpdateProblem(
  config: AppConfig,
  update: { id: string; displayName?: string | undefined }
): string | null {
  const custom = config.custom_providers ?? {}
  if (!Object.hasOwn(custom, update.id)) return 'There is no custom provider with this id.'
  if (update.displayName === undefined) return null
  const others = providerUniverse(Object.keys(custom))
    .filter((id) => id !== update.id)
    .map((id) => ({ id, label: providerLabel(id, custom) }))
  return customProviderNameProblem(update.displayName, update.id, others)
}

function applyConfigPatch(
  ctx: IpcContext,
  config: AppConfig,
  patch: z.infer<typeof configPatchSchema>
): void {
  if (patch.api_provider !== undefined) config.api_provider = patch.api_provider
  if (patch.last_system_prompt_name !== undefined) {
    config.last_system_prompt_name = patch.last_system_prompt_name
  }
  if (patch.theme_mode !== undefined) config.theme_mode = patch.theme_mode
  if (patch.theme_name !== undefined) config.theme_name = patch.theme_name
  if (patch.design_style !== undefined) config.design_style = patch.design_style
  if (patch.custom_accent_color !== undefined) config.custom_accent_color = patch.custom_accent_color
  if (patch.ui_zoom !== undefined) config.ui_zoom = patch.ui_zoom
  if (patch.auto_system_prompt !== undefined) {
    config.auto_system_prompt = patch.auto_system_prompt
  }
  if (patch.generation_output_type !== undefined) {
    config.generation_output_type = patch.generation_output_type
  }
  if (patch.history_panel_visible !== undefined) {
    config.history_panel_visible = patch.history_panel_visible
  }
  if (patch.history_panel_width !== undefined) {
    config.history_panel_width = patch.history_panel_width
  }
  if (patch.settings_sidebar_collapsed !== undefined) {
    config.settings_sidebar_collapsed = patch.settings_sidebar_collapsed
  }
  if (patch.settings_sidebar_width !== undefined) {
    config.settings_sidebar_width = patch.settings_sidebar_width
  }
  if (patch.nav_pane_collapsed !== undefined) {
    config.nav_pane_collapsed = patch.nav_pane_collapsed
  }
  if (patch.expanded_settings_sections !== undefined) {
    config.expanded_settings_sections = [...patch.expanded_settings_sections]
  }
  if (patch.history_density !== undefined) config.history_density = patch.history_density
  if (patch.history_view_mode !== undefined) {
    config.history_view_mode = patch.history_view_mode
  }
  if (patch.send_with_enter !== undefined) config.send_with_enter = patch.send_with_enter
  if (patch.startup_tab !== undefined) config.startup_tab = patch.startup_tab
  if (patch.last_tab_route !== undefined) config.last_tab_route = patch.last_tab_route
  // Turning it off keeps `window_bounds`; the next launch maximizes regardless.
  if (patch.window_restore_bounds !== undefined) config.window_restore_bounds = patch.window_restore_bounds
  if (patch.svg_studio_provider_override !== undefined) {
    config.svg_studio_provider_override = patch.svg_studio_provider_override
  }
  if (patch.bulk_analysis_provider_override !== undefined) {
    config.bulk_analysis_provider_override = patch.bulk_analysis_provider_override
  }
  // The automatic temp clean-up, and clearing the default save folder.
  if (patch.temp_auto_clean_days !== undefined) config.temp_auto_clean_days = patch.temp_auto_clean_days
  if (patch.default_save_folder !== undefined) config.default_save_folder = patch.default_save_folder
  // Notifications when long work finishes in the background.
  if (patch.notify_when_done !== undefined) config.notify_when_done = patch.notify_when_done
  if (patch.notify_sound !== undefined) config.notify_sound = patch.notify_sound
  // The request timeouts merge field by field; MAIN reads them as each request starts.
  if (patch.request_timeout_seconds !== undefined) {
    const next = { ...config.request_timeout_seconds }
    for (const kind of REQUEST_TIMEOUT_KINDS) {
      const value = patch.request_timeout_seconds[kind]
      if (value !== undefined) next[kind] = value
    }
    config.request_timeout_seconds = next
  }

  if (patch.visible_providers !== undefined) {
    // ConfigProvider.updateVisibleProviders:
    // an empty list resets to "all", and a hidden active provider falls back to
    // the first visible one.
    const requested = patch.visible_providers ?? []
    config.visible_providers = requested.length === 0 ? null : [...requested]
    const visible = ctx.config.visibleProviders()
    if (!visible.includes(config.api_provider)) {
      config.api_provider = visible[0] ?? BUILT_IN_PROVIDERS[0]!
    }
  }

  if (patch.providerBaseUrl) {
    const target = config.providers[patch.providerBaseUrl.provider]
    if (target) target.api_base_url = patch.providerBaseUrl.url.trim()
  }
  if (patch.providerSelectedModels) {
    const { provider, models } = patch.providerSelectedModels
    const target = config.providers[provider]
    if (target) target.selected_models = [...models]
  }
  if (patch.ollamaKeepAlive !== undefined) {
    const target = config.providers['Ollama']
    if (target) target.keep_alive = patch.ollamaKeepAlive
  }
  if (patch.lmStudioUnloadAfterResponse !== undefined) {
    const target = config.providers['LM Studio']
    if (target) target.unload_after_response = patch.lmStudioUnloadAfterResponse
  }
  if (patch.unslothUnloadAfterResponse !== undefined) {
    const target = config.providers[UNSLOTH_PROVIDER_ID]
    if (target) target.unload_after_response = patch.unslothUnloadAfterResponse
  }
  if (patch.unslothServerTools !== undefined) {
    const target = config.providers[UNSLOTH_PROVIDER_ID]
    if (target) target.unsloth_server_tools = patch.unslothServerTools
  }
  if (patch.freeRoute !== undefined) {
    // ConfigProvider.updateFreeRoute. A
    // route that is not offered any more resolves to the default one, so no
    // patch can point the provider back at the removed relay.
    const target = config.providers['Free']
    if (target) {
      const route = resolveFreeRoute(patch.freeRoute)
      target.free_route = route.id
      target.api_base_url = route.baseUrl
    }
  }
  if (patch.googleThinkingLevel) {
    const target = config.providers[patch.googleThinkingLevel.provider]
    if (target) target.google_thinking_level = patch.googleThinkingLevel.level
  }
  if (patch.googleSearchGrounding) {
    const target = config.providers[patch.googleSearchGrounding.provider]
    if (target) target.google_search_grounding = patch.googleSearchGrounding.value
  }
  if (patch.googleSafetyOff) {
    const target = config.providers[patch.googleSafetyOff.provider]
    if (target) target.google_safety_off = patch.googleSafetyOff.value
  }

  if (patch.localEnhancer) {
    // Every field lives on the Local Enhancer's provider entry, where the Flutter app wrote
    // its `Wan2GP` entry (renamed on load). `modelId` goes into `selected_models`
    // because that is where `ConfigProvider.updateWan2gpModelId` puts it,
    // which is also what makes the ordinary model picker persist it.
    const target = ctx.config.providerConfig(LOCAL_ENHANCER_PROVIDER_ID)
    const next = patch.localEnhancer
    if (next.modelId !== undefined) target.selected_models = [next.modelId]
    if (next.autoUnload !== undefined) target.local_enhancer_auto_unload = next.autoUnload
    if (next.mode !== undefined) target.local_enhancer_mode = next.mode
    if (next.maxNewTokens !== undefined) target.local_enhancer_max_new_tokens = next.maxNewTokens
    if (next.temperature !== undefined) target.local_enhancer_temperature = next.temperature
    if (next.topP !== undefined) target.local_enhancer_top_p = next.topP
    if (next.seed !== undefined) target.local_enhancer_seed = next.seed
    if (next.thinking !== undefined) target.local_enhancer_thinking = next.thinking
    if (next.videoFps !== undefined) target.local_enhancer_video_fps = next.videoFps
    // An empty field, or one of the app's own defaults, is stored as null, so the
    // build keeps following the app's tested default as it is raised in later releases.
    if (next.llamaCppBuild !== undefined) {
      target.llama_cpp_build = pinnedLlamaCppBuild(next.llamaCppBuild)
    }
    // Null (detected) or the backend chosen; MAIN applies it through `localEnhancer:applySettings`.
    if (next.llamaCppBackend !== undefined) target.llama_cpp_backend = next.llamaCppBackend
    if (next.storageMode !== undefined) {
      target.local_enhancer_storage_mode = next.storageMode
    }
    if (next.customPath !== undefined) {
      target.local_enhancer_custom_path = next.customPath.trim()
    }
  }

  if (patch.addCustomProvider) {
    // ConfigProvider.addCustomProvider.
    const { name, baseUrl, color } = patch.addCustomProvider
    config.custom_providers ??= {}
    config.custom_providers[name] = { display_name: name, color: color ?? 0xff6366f1 }
    config.providers[name] = providerConfigSchema.parse({
      api_base_url: baseUrl.trim(),
      selected_models: []
    })
    const visible = [...(config.visible_providers ?? ctx.config.providerOptions())]
    if (!visible.includes(name)) visible.push(name)
    config.visible_providers = visible
  }

  if (patch.updateCustomProvider !== undefined) {
    // The name and colour change; the record key, the provider's id, never does.
    const { id, displayName, color } = patch.updateCustomProvider
    const entry = config.custom_providers?.[id]
    if (entry !== undefined) {
      if (displayName !== undefined) entry.display_name = displayName.trim()
      if (color !== undefined) entry.color = color
    }
  }

  if (patch.removeCustomProvider !== undefined) {
    // ConfigProvider.removeCustomProvider.
    const name = patch.removeCustomProvider
    if (config.custom_providers) delete config.custom_providers[name]
    delete config.providers[name]
    if (config.visible_providers) {
      config.visible_providers = config.visible_providers.filter((p) => p !== name)
    }
    if (config.api_provider === name) {
      const visible = ctx.config.visibleProviders()
      config.api_provider = visible[0] ?? BUILT_IN_PROVIDERS[0]!
    }
  }
}
