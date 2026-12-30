import { z } from 'zod'
import {
  CUSTOM_ACCENT_PATTERN,
  DESIGN_CHOICES,
  STARTUP_TABS,
  studioProviderOverrideSchema,
  tempAutoCleanDaysSchema
} from '../config'
import { LLAMA_CPP_BACKENDS, LOCAL_ENHANCER_STORAGE_MODES } from '../local-enhancer'
import { redactedConfigLikeSchema } from '../redacted'
import { requestTimeoutFieldSchema } from '../request-limits'
import { isTabRoute } from '../startup-route'
import { UI_ZOOM_MAX, UI_ZOOM_MIN } from '../ui-zoom'
import { localEnhancerModelIdSchema } from './local-enhancer'

/**
 * Config reads, patches and the provider-key setter, plus the `config:changed`
 * push. The renderer only ever sees a redacted config — API keys never cross
 * the bridge.
 */
export const CONFIG_CHANNELS = {
  configGet: 'config:get',
  configPatch: 'config:patch',
  configSetProviderApiKey: 'config:setProviderApiKey',
  configChanged: 'config:changed',
} as const

export const configPatchSchema = z
  .object({
    api_provider: z.string().optional(),
    last_system_prompt_name: z.string().optional(),
    theme_mode: z.enum(['system', 'light', 'dark']).optional(),
    theme_name: z.string().optional(),
    /** The active visual identity. Anything but a known choice is refused. */
    design_style: z.enum(DESIGN_CHOICES).optional(),
    /** The custom theme's colour: `#rrggbb`, or `''` to clear it. */
    custom_accent_color: z.union([z.literal(''), z.string().regex(CUSTOM_ACCENT_PATTERN)]).optional(),
    /** The interface size: a whole percentage inside the limits, nothing else. */
    ui_zoom: z.number().int().min(UI_ZOOM_MIN).max(UI_ZOOM_MAX).optional(),
    auto_system_prompt: z.boolean().optional(),
    generation_output_type: z.enum(['image', 'video']).optional(),
    visible_providers: z.array(z.string()).nullable().optional(),
    history_panel_visible: z.boolean().optional(),
    history_panel_width: z.number().optional(),
    settings_sidebar_collapsed: z.boolean().optional(),
    settings_sidebar_width: z.number().optional(),
    /** The navigation's rail form. */
    nav_pane_collapsed: z.boolean().optional(),
    expanded_settings_sections: z.array(z.string()).optional(),
    history_density: z.enum(['comfortable', 'compact']).optional(),
    history_view_mode: z.enum(['folders', 'recent']).optional(),
    send_with_enter: z.boolean().optional(),
    /** The tab the app opens on. */
    startup_tab: z.enum(STARTUP_TABS).optional(),
    /** The tab route the user was on last; one of the nine tabs' routes only. */
    last_tab_route: z.string().refine(isTabRoute, 'Not a tab route').optional(),
    /**
     * Reopen the window where it was. `window_bounds` itself is MAIN's to write
     * and is not patchable.
     */
    window_restore_bounds: z.boolean().optional(),
    /** SVG Studio's and Bulk Analysis's own provider; `null` follows the chat's. */
    svg_studio_provider_override: studioProviderOverrideSchema.strict().nullable().optional(),
    bulk_analysis_provider_override: studioProviderOverrideSchema.strict().nullable().optional(),
    /** Delete temporary files older than 1, 7 or 30 days; 0 is never. */
    temp_auto_clean_days: tempAutoCleanDaysSchema.optional(),
    /**
     * Only clearing travels here. A folder is chosen through MAIN's own dialog
     * (`storage.chooseSaveFolder`), so the renderer never sends a path.
     */
    default_save_folder: z.null().optional(),
    /** A notification when long work finishes in the background, and its sound. */
    notify_when_done: z.boolean().optional(),
    notify_sound: z.boolean().optional(),
    /**
     * Any of the four request timeouts, whole seconds inside its range, or `null`
     * for the default. A field left out keeps its value; an out-of-range one fails the patch.
     */
    request_timeout_seconds: z
      .object({
        chat: requestTimeoutFieldSchema('chat').nullable().optional(),
        svg: requestTimeoutFieldSchema('svg').nullable().optional()
      })
      .strict()
      .optional(),
    // Per-provider mutations, applied to config.providers[provider].
    providerBaseUrl: z.object({ provider: z.string(), url: z.string() }).optional(),
    providerSelectedModels: z
      .object({ provider: z.string(), models: z.array(z.string()) })
      .optional(),
    ollamaKeepAlive: z.number().optional(),
    lmStudioUnloadAfterResponse: z.boolean().optional(),
    /** Unsloth Studio unloads the model after each reply (`POST /v1/unload`). */
    unslothUnloadAfterResponse: z.boolean().optional(),
    /**
     * Unsloth Studio's own server-side tools (web search, code execution) may run. The
     * renderer writes `true` only after the user confirmed what it allows.
     */
    unslothServerTools: z.boolean().optional(),
    freeRoute: z.string().optional(),
    googleThinkingLevel: z
      .object({ provider: z.enum(['Google', 'Vertex AI']), level: z.string().nullable() })
      .optional(),
    googleSearchGrounding: z
      .object({ provider: z.enum(['Google', 'Vertex AI']), value: z.boolean() })
      .optional(),
    googleSafetyOff: z
      .object({ provider: z.enum(['Google', 'Vertex AI']), value: z.boolean() })
      .optional(),
    /**
     * The Local Enhancer's own settings, all of which live under
     * its own provider entry. Grouped because the config screen saves the whole
     * form at once — `Wan2GPConfigScreen._save` awaits twelve `ConfigProvider`
     * updates together — and one round trip
     * cannot leave half of them applied.
     */
    localEnhancer: z
      .object({
        modelId: localEnhancerModelIdSchema,
        autoUnload: z.boolean(),
        mode: z.string(),
        maxNewTokens: z.number().int(),
        temperature: z.number(),
        topP: z.number(),
        seed: z.number().int(),
        thinking: z.boolean(),
        videoFps: z.number(),
        llamaCppBuild: z.string(),
        /** Null follows the computer (detected in MAIN). */
        llamaCppBackend: z.enum(LLAMA_CPP_BACKENDS).nullable(),
        storageMode: z.enum(LOCAL_ENHANCER_STORAGE_MODES),
        customPath: z.string()
      })
      .partial()
      .optional(),
    addCustomProvider: z
      .object({ name: z.string(), baseUrl: z.string(), color: z.number().optional() })
      .optional(),
    removeCustomProvider: z.string().optional(),
    /**
     * A custom provider's display name and colour, edited after it was added.
     * `id` is its record key in `custom_providers`, which never changes (conversations and
     * `visible_providers` refer to it). MAIN refuses an unknown id, a blank name and a name
     * another provider has (`customProviderNameProblem`). It carries no URL and no key.
     */
    updateCustomProvider: z
      .object({
        id: z.string(),
        displayName: z.string().optional(),
        color: z.number().int().min(0).max(0xffffffff).optional()
      })
      .strict()
      .optional()
  })
  .strict()

export type ConfigPatch = z.infer<typeof configPatchSchema>

export const setProviderApiKeySchema = z.object({
  provider: z.string(),
  key: z.string().nullable()
})

export { redactedConfigLikeSchema }
