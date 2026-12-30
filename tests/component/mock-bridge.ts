import { vi } from 'vitest'
import { redactConfig, defaultConfig, resolveFreeRoute, type AppConfig } from '@shared/config'
import {
  STORAGE_FOLDER_IDS,
  type SettingsExportResult,
  type SettingsImportPreview,
} from '@shared/ipc'
import type {
  ChatEvent,
  LocalEnhancerInstallState,
  LocalEnhancerModelEntryState,
  LocalEnhancerHubDownload,
  LocalEnhancerHubDownloadResult,
  LocalEnhancerHubPage,
  LocalEnhancerHubRepository,
  LocalEnhancerModelList,
  LocalEnhancerOwnFilesState,
  LocalEnhancerStatusPayload,
  PipelineRequest,
  PipelineResult,
  LoginItemStatus,
  NotificationOpen,
  WorkDoneReport,
  StorageOpenTarget,
  StorageSummary,
} from '@shared/ipc'
import { pinnedLlamaCppBuild } from '@shared/local-enhancer'
import { localEnhancerModelBook, type LocalEnhancerCatalogModel } from '@shared/local-enhancer-models'
import { bundledLocalEnhancerCatalog } from '../unit/local-enhancer-test-catalog'
import type { Conversation, Folder, Message, ModelInfo, UniversalPromptData } from '@shared/models'

export interface MockBridgeState {
  config: AppConfig
  // ── Bulk Analysis ──
  /** What `bulkAnalysis.pickFolder` resolves with next; `null` is a cancelled dialog. */
  bulkAnalysisPickedFolder: string | null
  /** What `bulkAnalysis.detectImages` resolves with, regardless of the folder passed. */
  bulkAnalysisDetectedImages: string[]
  /** `scanned` counts pushed to `onDetectProgress` before `detectImages` resolves. */
  bulkAnalysisDetectProgress: number[]
  bulkAnalysisSavedTextFiles: { imagePath: string; contents: string }[]
  bulkAnalysisReadThumbnailCalls: string[]
  conversations: Conversation[]
  universalData: UniversalPromptData
  promptLibraryFavorites: string[]
  messagesById: Record<string, Message[]>
  folders: Folder[]
  models: ModelInfo[]
  predefined: Record<string, Record<string, { content: string; category: string; types: string[]; examples: string[] }>>
  custom: Record<string, { content: string; category: string; types: string[]; examples: string[] }>
  usage: { favorites: string[]; recent: string[] }
  /** Blocks `conversations.list` until resolved, to observe Home's pending state. */
  conversationsListGate: Promise<void> | null
  /** Makes `universalPrompts.load` reject, to observe Home's failed-load state. */
  universalPromptsError: Error | null
  /** Chunks the next startChat call will emit, in order. */
  scriptedChunks: string[]
  /** When true, startChat never completes until cancelChat is called. */
  hangUntilCancelled: boolean
  startedChats: { runId: string; provider: string; model: string }[]
  cancelledRuns: string[]
  openedUrls: string[]
  /** what `files.saveExport` was asked to save, in order. */
  savedExports: { suggestedName: string; contents: string; extension: 'txt' | 'json' | 'md' }[]

  // ── the launch-time flows ──
  /**
   * what `app.loginItem` reports. Unavailable by default, as in every build but
   * the installed one; `app.setLoginItem` records each request and, when available, turns it.
   */
  loginItem: LoginItemStatus
  loginItemRequests: boolean[]
  /**
   * notifications. `workDoneReports` records each `app.notifyWorkDone`;
   * `testNotificationShown` is what `app.testNotification` answers (`testNotificationCalls` counts
   * them); `emitNotificationOpen` plays a click on a notification to every `onNotificationOpen`
   * listener, as MAIN's event would.
   */
  workDoneReports: WorkDoneReport[]
  testNotificationShown: boolean
  testNotificationCalls: number
  notificationOpenListeners: Array<(target: NotificationOpen) => void>
  /**
   * what `storage.summary` answers (every folder empty under a test root), and
   * whether it fails instead. `storageSummaryCalls` counts the walks asked for; the folders
   * `storage.openFolder` was asked to open are recorded, and `storage.chooseSaveFolder` stores
   * `storageNextSaveFolder` (null is a cancelled dialog) and pushes the config, as MAIN does.
   */
  storageSummary: StorageSummary
  storageSummaryFails: boolean
  storageSummaryCalls: number
  storageOpened: StorageOpenTarget[]
  storageNextSaveFolder: string | null
  /**
   * the settings file. `settingsExport` is what "Export settings…" answers (`null`
   * fails it); `settingsImportPreview` what the import's open dialog and read answer (`null` fails
   * it). Applying records the token and merges `settingsImportPatch` into the config, as MAIN's
   * import would; a reset records itself and merges `settingsResetPatch`. Both push the config.
   */
  settingsExport: SettingsExportResult | null
  settingsExportCalls: number
  settingsImportPreview: SettingsImportPreview | null
  settingsImportPatch: Partial<AppConfig>
  settingsImportApplied: string[]
  settingsImportDiscarded: number
  settingsResetPatch: Partial<AppConfig>
  settingsResetCalls: number
  /** What `providers.runPipeline` resolves with next, and every request seen. */
  pipelineResult: PipelineResult
  pipelineRequests: PipelineRequest[]
  /** What `files.pickImages` returns next. */
  pickedImages: { path: string; name: string }[]
  /** What a generated audio clip reads as. */
  audioDataUrl: string
  /** What `files.pickVideos` returns next. */
  pickedVideos: { path: string; name: string }[]

  // ── SVG Studio ──
  /** What `svgGeneration.generate` resolves with. */
  svgGenerateResult: string
  /** When set, `svgGeneration.generate` rejects with it. */
  svgGenerateError: Error | null
  /** When true, generate never settles until `svgGeneration.cancel` is called. */
  svgGenerateHangs: boolean
  svgGenerateRequests: unknown[]
  svgCancelledRuns: string[]
  savedSvgExports: { kind: string; suggestedName: string; payload: unknown }[]
  /** The path each save resolves with; `null` stands for a cancelled dialog. */
  svgSavePath: string | null
  svgOpenInBrowserResult: boolean
  svgOpenedInBrowser: string[]
  /** What `localEnhancer:status` answers, and what a `load` settles on. */
  localEnhancerStatus: LocalEnhancerStatusPayload
  localEnhancerInstallState: LocalEnhancerInstallState
  /** What `localEnhancer:catalog` answers: MAIN's catalogue in use, the bundled one by default. */
  localEnhancerCatalog: LocalEnhancerCatalogModel[]
  /** When set, the matching call rejects with it. */
  localEnhancerInstallError: Error | null
  localEnhancerLoadError: Error | null
  /** Blocks `installRuntime` / `load` until `localEnhancer.cancel` is called. */
  localEnhancerHangs: boolean
  localEnhancerInstallCalls: number
  localEnhancerLoadCalls: string[]
  localEnhancerUnloadCalls: number
  localEnhancerCancelCalls: number
  localEnhancerApplyCalls: number
  /** what MAIN's folder dialog answers next; null = the dialog is cancelled. */
  localEnhancerNextStorageFolder: string | null
  localEnhancerOpenStorageCalls: number
  localEnhancerLatestBuild: string
  /** Status frames pushed to `onChanged` while an install or load runs. */
  localEnhancerProgress: LocalEnhancerStatusPayload[]
  /** what `localEnhancer:modelList` answers (and every model-list action, after its change). */
  localEnhancerModelList: LocalEnhancerModelList
  /** Each model-list call, as `<action>:<id>` (`check:now`, `check:due` for the catalogue). */
  localEnhancerModelCalls: string[]
  /** Thrown by the next model-list action (download, cancel, delete), then cleared. */
  localEnhancerModelError: Error | null
  /** every own-files call, in order (`refresh`, `add`, `remove:<folder id>`, `open:<folder id>`, `lmstudio:on|off`). */
  localEnhancerOwnCalls: string[]
  /** The answer the next `addOwnFolder` gives (a cancelled dialog by default). */
  localEnhancerAddFolderResult: { readonly added: boolean; readonly own?: LocalEnhancerOwnFilesState } | Error
  /**
   * what the search of Hugging Face answers, each in turn (the last one stays); an Error is thrown, and a
   * promise is waited for. `localEnhancerHubCalls` is every call, in order.
   */
  localEnhancerHubPages: (LocalEnhancerHubPage | Error | Promise<LocalEnhancerHubPage>)[]
  localEnhancerHubRepository: LocalEnhancerHubRepository | Error | Promise<LocalEnhancerHubRepository>
  localEnhancerHubDownloadResult: LocalEnhancerHubDownloadResult | Error | Promise<LocalEnhancerHubDownloadResult>
  localEnhancerHubCalls: string[]
  /** Whether `checkCatalog` answers that the catalogue in use changed. */
  localEnhancerCheckChanged: boolean
  /** Pushes `localEnhancer:modelsChanged`. */
  pushLocalEnhancerModels: (view: LocalEnhancerModelList) => void
}

/**
 * Applies the same structured patch keys `registerConfig` handles in MAIN, so a
 * component test exercises the real IPC shape rather than a flattened one.
 */
function applyPatch(config: AppConfig, patch: Record<string, unknown>): void {
  for (const [key, value] of Object.entries(patch)) {
    switch (key) {
      case 'providerBaseUrl': {
        const { provider, url } = value as { provider: string; url: string }
        const target = config.providers[provider]
        if (target) target.api_base_url = url.trim()
        break
      }
      case 'providerSelectedModels': {
        const { provider, models } = value as { provider: string; models: string[] }
        const target = config.providers[provider]
        if (target) target.selected_models = [...models]
        break
      }
      case 'freeRoute': {
        const target = config.providers['Free']
        if (target) {
          const route = resolveFreeRoute(value as string)
          target.free_route = route.id
          target.api_base_url = route.baseUrl
        }
        break
      }
      case 'ollamaKeepAlive': {
        const target = config.providers['Ollama']
        if (target) target.keep_alive = value as number
        break
      }
      case 'lmStudioUnloadAfterResponse': {
        const target = config.providers['LM Studio']
        if (target) target.unload_after_response = value as boolean
        break
      }
      case 'unslothUnloadAfterResponse': {
        const target = config.providers['Unsloth']
        if (target) target.unload_after_response = value as boolean
        break
      }
      case 'unslothServerTools': {
        const target = config.providers['Unsloth']
        if (target) target.unsloth_server_tools = value as boolean
        break
      }
      case 'googleThinkingLevel': {
        const { provider, level } = value as { provider: string; level: string | null }
        const target = config.providers[provider]
        if (target) target.google_thinking_level = level
        break
      }
      case 'googleSearchGrounding': {
        const { provider, value: on } = value as { provider: string; value: boolean }
        const target = config.providers[provider]
        if (target) target.google_search_grounding = on
        break
      }
      case 'googleSafetyOff': {
        const { provider, value: on } = value as { provider: string; value: boolean }
        const target = config.providers[provider]
        if (target) target.google_safety_off = on
        break
      }
      case 'localEnhancer': {
        // Mirrors `applyConfigPatch`'s Local Enhancer arm: every field lands on
        // `providers['local_enhancer']` under the Flutter key names.
        const next = value as Record<string, unknown>
        const target = config.providers['local_enhancer']
        if (!target) break
        if (next['modelId'] !== undefined) target.selected_models = [next['modelId'] as string]
        if (next['autoUnload'] !== undefined) {
          target.local_enhancer_auto_unload = next['autoUnload'] as boolean
        }
        if (next['mode'] !== undefined) target.local_enhancer_mode = next['mode'] as string
        if (next['maxNewTokens'] !== undefined) {
          target.local_enhancer_max_new_tokens = next['maxNewTokens'] as number
        }
        if (next['temperature'] !== undefined) {
          target.local_enhancer_temperature = next['temperature'] as number
        }
        if (next['topP'] !== undefined) target.local_enhancer_top_p = next['topP'] as number
        if (next['seed'] !== undefined) target.local_enhancer_seed = next['seed'] as number
        if (next['thinking'] !== undefined) target.local_enhancer_thinking = next['thinking'] as boolean
        if (next['videoFps'] !== undefined) target.local_enhancer_video_fps = next['videoFps'] as number
        if (next['llamaCppBuild'] !== undefined) {
          target.llama_cpp_build = pinnedLlamaCppBuild(next['llamaCppBuild'] as string)
        }
        if (next['llamaCppBackend'] !== undefined) {
          target.llama_cpp_backend = next['llamaCppBackend'] as string | null
        }
        if (next['storageMode'] !== undefined) {
          target.local_enhancer_storage_mode = next['storageMode'] as string
        }
        if (next['customPath'] !== undefined) {
          target.local_enhancer_custom_path = (next['customPath'] as string).trim()
        }
        break
      }
      case 'request_timeout_seconds': {
        // MAIN merges the timeouts field by field; a field left out keeps its value.
        const next = { ...config.request_timeout_seconds }
        for (const [kind, seconds] of Object.entries(value as Record<string, number | null | undefined>)) {
          if (seconds !== undefined) next[kind as keyof typeof next] = seconds
        }
        config.request_timeout_seconds = next
        break
      }
      case 'addCustomProvider': {
        const { name, baseUrl, color } = value as {
          name: string
          baseUrl: string
          color?: number
        }
        config.custom_providers ??= {}
        config.custom_providers[name] = {
          display_name: name,
          color: color ?? 0xff6366f1
        }
        config.providers[name] = {
          api_base_url: baseUrl.trim(),
          selected_models: []
        } as AppConfig['providers'][string]
        break
      }
      case 'updateCustomProvider': {
        // MAIN's apply step; the refusals are proved against MAIN itself.
        const { id, displayName, color } = value as { id: string; displayName?: string; color?: number }
        const entry = config.custom_providers?.[id]
        if (entry === undefined) throw new Error('There is no custom provider with this id.')
        if (displayName !== undefined) entry.display_name = displayName.trim()
        if (color !== undefined) entry.color = color
        break
      }
      case 'removeCustomProvider': {
        const name = value as string
        if (config.custom_providers) delete config.custom_providers[name]
        delete config.providers[name]
        break
      }
      default:
        ;(config as unknown as Record<string, unknown>)[key] = value
    }
  }
}

/**
 * a model list for `models`, every one not downloaded, nothing queued, on a drive with 500 GB free,
 * the bundled list never checked; `entries` overrides some models' states by id.
 */
export function localEnhancerModelListFor(
  models: readonly LocalEnhancerCatalogModel[],
  entries: Readonly<Record<string, Partial<LocalEnhancerModelEntryState>>> = {},
  overrides: Partial<Omit<LocalEnhancerModelList, 'entries'>> = {}
): LocalEnhancerModelList {
  return {
    entries: models.map((model) => ({
      id: model.id,
      state: 'missing',
      receivedBytes: 0,
      checking: false,
      bytesOnDisk: 0,
      missingBytes: model.totalBytes,
      filesOnDisk: 0,
      files: 2,
      fits: true,
      needsBuild: null,
      inUse: false,
      failure: null,
      ...entries[model.id]
    })),
    freeBytes: 500 * 1024 ** 3,
    llamaBuild: 'b13677',
    deleting: null,
    waiting: [],
    catalog: { revision: 1 },
    own: localEnhancerOwnFilesFor(),
    hub: [],
    ...overrides
  }
}

/** a model chosen on Hugging Face, complete and checked, as the model list carries it. */
export function localEnhancerHubDownloadFor(overrides: Partial<LocalEnhancerHubDownload> = {}): LocalEnhancerHubDownload {
  return {
    id: 'own:1f1f1f1f1f1f1f1f',
    repository: 'lamps/Lantern-GGUF',
    name: 'lantern-9b-Q4_K_M',
    quantisation: 'Q4_K_M',
    licence: 'apache-2.0',
    totalBytes: 5 * 1024 ** 3,
    parts: 1,
    projector: false,
    state: 'downloaded',
    receivedBytes: 0,
    checking: false,
    bytesOnDisk: 5 * 1024 ** 3,
    missingBytes: 0,
    filesOnDisk: 1,
    files: 1,
    fits: true,
    inUse: false,
    failure: null,
    problem: null,
    ...overrides
  }
}

/** the own files' part of the model list: walked, nothing found, the app's folder not made, LM Studio not found. */
export function localEnhancerOwnFilesFor(overrides: Partial<LocalEnhancerOwnFilesState> = {}): LocalEnhancerOwnFilesState {
  return {
    walking: false,
    walkedAt: 1_700_000_000_000,
    files: [],
    folders: [
      { id: '0a0a0a0a0a0a0a0a', kind: 'app', where: 'D:/Models/your_gguf_files', state: 'notMade', models: 0, skipped: 0, problems: [], moreProblems: 0, truncated: false },
      { id: '0b0b0b0b0b0b0b0b', kind: 'lmstudio', where: null, state: 'notFound', models: 0, skipped: 0, problems: [], moreProblems: 0, truncated: false }
    ],
    lmStudio: true,
    ...overrides
  }
}

export function installMockBridge(
  overrides: Partial<MockBridgeState> = {}
): MockBridgeState {
  const state: MockBridgeState = {
    config: defaultConfig(),
    bulkAnalysisPickedFolder: null,
    bulkAnalysisDetectedImages: [],
    bulkAnalysisDetectProgress: [],
    bulkAnalysisSavedTextFiles: [],
    bulkAnalysisReadThumbnailCalls: [],
    conversations: [],
    // The real catalog is a 2 MB bundled asset; component tests inject the
    // smallest shape that still exercises Home's group/take(4) walk.
    universalData: {
      title: 'Universal Prompts Collection',
      description: 'Fixture',
      totalPrompts: 0,
      groups: {}
    },
    promptLibraryFavorites: [],
    conversationsListGate: null,
    universalPromptsError: null,
    messagesById: {},
    folders: [],
    models: [],
    predefined: {
      General: {
        'Default Image-to-Prompt': {
          content: 'describe the image',
          category: 'General',
          types: ['I2T'],
          examples: ['an example input']
        }
      }
    },
    custom: {},
    usage: { favorites: [], recent: [] },
    scriptedChunks: [],
    hangUntilCancelled: false,
    startedChats: [],
    cancelledRuns: [],
    openedUrls: [],
    savedExports: [],
    loginItem: { available: false, enabled: false, reason: 'Available in the installed app' },
    loginItemRequests: [],
    workDoneReports: [],
    testNotificationShown: true,
    testNotificationCalls: 0,
    notificationOpenListeners: [],
    storageSummary: {
      root: 'C:\\Test\\ai_prompt_writer',
      folders: STORAGE_FOLDER_IDS.map((id) =>
        id === 'temp_images'
          ? { id, bytes: 5 * 1024 * 1024, files: 1234, truncated: false }
          : { id, bytes: 0, files: 0, truncated: false }
      )
    },
    storageSummaryFails: false,
    storageSummaryCalls: 0,
    storageOpened: [],
    storageNextSaveFolder: null,
    settingsExport: { status: 'cancelled', fileName: null },
    settingsExportCalls: 0,
    settingsImportPreview: { status: 'cancelled' },
    settingsImportPatch: {},
    settingsImportApplied: [],
    settingsImportDiscarded: 0,
    settingsResetPatch: {},
    settingsResetCalls: 0,
    pipelineResult: { kind: 'coCreatorRefine', prompt: 'x' },
    pipelineRequests: [],
    pickedImages: [],
    audioDataUrl: 'data:audio/wav;base64,UklGRg==',
    pickedVideos: [],
    svgGenerateResult: '<svg viewBox="0 0 10 10"><rect width="10" height="10"/></svg>',
    svgGenerateError: null,
    svgGenerateHangs: false,
    svgGenerateRequests: [],
    svgCancelledRuns: [],
    savedSvgExports: [],
    svgSavePath: '/saved/export',
    svgOpenInBrowserResult: true,
    svgOpenedInBrowser: [],
    localEnhancerStatus: {
      state: 'idle',
      statusText: 'No model loaded.',
      loadedModelId: null,
      serverBaseUrl: null,
      llamaBuild: 'b8683',
      storageRoot: 'C:/le',
      progress: null
    },
    localEnhancerInstallState: {
      llamaCppInstalled: false,
      llamaBuild: 'b8683',
      llamaBackend: 'cuda',
      detectedBackend: 'cuda',
      storageRoot: 'C:/le',
      downloadedModelIds: []
    },
    localEnhancerCatalog: [...localEnhancerModelBook(bundledLocalEnhancerCatalog()).models],
    localEnhancerInstallError: null,
    localEnhancerLoadError: null,
    localEnhancerHangs: false,
    localEnhancerInstallCalls: 0,
    localEnhancerLoadCalls: [],
    localEnhancerUnloadCalls: 0,
    localEnhancerCancelCalls: 0,
    localEnhancerApplyCalls: 0,
    localEnhancerNextStorageFolder: null,
    localEnhancerOpenStorageCalls: 0,
    localEnhancerLatestBuild: 'b9999',
    localEnhancerProgress: [],
    localEnhancerModelList: localEnhancerModelListFor(localEnhancerModelBook(bundledLocalEnhancerCatalog()).models),
    localEnhancerModelCalls: [],
    localEnhancerModelError: null,
    localEnhancerOwnCalls: [],
    localEnhancerAddFolderResult: { added: false },
    localEnhancerCheckChanged: false,
    localEnhancerHubPages: [{ words: '', sort: 'downloads', results: [], leftOut: 0, more: false }],
    localEnhancerHubRepository: new Error('no repository was set'),
    localEnhancerHubDownloadResult: new Error('no download was set'),
    localEnhancerHubCalls: [],
    pushLocalEnhancerModels: () => undefined,
    ...overrides
  }

  const bulkAnalysisProgressListeners = new Set<(payload: { scanned: number }) => void>()
  const chatListeners = new Set<(event: ChatEvent) => void>()
  const svgCancelWaiters = new Map<string, () => void>()
  const configListeners = new Set<(config: unknown) => void>()

  const localEnhancerListeners = new Set<(status: LocalEnhancerStatusPayload) => void>()
  const localEnhancerModelListeners = new Set<(view: LocalEnhancerModelList) => void>()
  state.pushLocalEnhancerModels = (view) => {
    state.localEnhancerModelList = view
    localEnhancerModelListeners.forEach((listener) => listener(view))
  }
  const localEnhancerModelAction = async (
    action: 'download' | 'cancel' | 'delete',
    modelId: string
  ): Promise<LocalEnhancerModelList> => {
    state.localEnhancerModelCalls.push(`${action}:${modelId}`)
    const error = state.localEnhancerModelError
    if (error !== null) {
      state.localEnhancerModelError = null
      throw error
    }
    const nextState = { download: 'waiting', cancel: 'missing', delete: 'missing' } as const
    state.localEnhancerModelList = {
      ...state.localEnhancerModelList,
      entries: state.localEnhancerModelList.entries.map((entry) =>
        entry.id === modelId
          ? {
              ...entry,
              state: nextState[action],
              receivedBytes: 0,
              ...(action === 'delete' ? { bytesOnDisk: 0, filesOnDisk: 0 } : {})
            }
          : entry
      )
    }
    return state.localEnhancerModelList
  }
  /** the same for a model chosen on Hugging Face. */
  const localEnhancerHubAction = async (action: 'hubResume' | 'hubCancel' | 'hubDelete', modelId: string): Promise<LocalEnhancerModelList> => {
    state.localEnhancerHubCalls.push(`${action}:${modelId}`)
    const error = state.localEnhancerModelError
    if (error !== null) {
      state.localEnhancerModelError = null
      throw error
    }
    const { hub, own } = state.localEnhancerModelList
    state.localEnhancerModelList = {
      ...state.localEnhancerModelList,
      hub:
        action === 'hubDelete'
          ? hub.filter((one) => one.id !== modelId)
          : hub.map((one) => (one.id === modelId ? { ...one, failure: null, state: action === 'hubResume' ? ('waiting' as const) : ('missing' as const) } : one)),
      own: action === 'hubDelete' ? { ...own, files: own.files.filter((file) => file.id !== modelId) } : own
    }
    return state.localEnhancerModelList
  }
  const answered = async <T>(answer: T | Error | Promise<T>): Promise<T> => {
    const value = await answer
    if (value instanceof Error) throw value
    return value
  }
  const nextHubPage = (): Promise<LocalEnhancerHubPage> => {
    const [page] = state.localEnhancerHubPages.length > 1 ? state.localEnhancerHubPages.splice(0, 1) : state.localEnhancerHubPages
    return answered(page ?? new Error('no page was set'))
  }
  let localEnhancerCancelWaiter: (() => void) | null = null

  const api = {
    window: {
      minimize: vi.fn(async () => undefined),
      toggleMaximize: vi.fn(async () => false),
      close: vi.fn(async () => undefined),
      isMaximized: vi.fn(async () => false),
      onMaximizeChanged: vi.fn(() => () => undefined)
    },
    app: {
      version: vi.fn(async () => '1.5.0'),
      loginItem: vi.fn(async () => state.loginItem),
      setLoginItem: vi.fn(async (openAtLogin: boolean) => {
        state.loginItemRequests.push(openAtLogin)
        if (state.loginItem.available) state.loginItem = { ...state.loginItem, enabled: openAtLogin }
        return state.loginItem
      }),
      notifyWorkDone: vi.fn(async (report: WorkDoneReport) => {
        state.workDoneReports.push(report)
      }),
      testNotification: vi.fn(async () => {
        state.testNotificationCalls += 1
        return { shown: state.testNotificationShown }
      }),
      onNotificationOpen: vi.fn((listener: (target: NotificationOpen) => void) => {
        state.notificationOpenListeners.push(listener)
        return () => {
          state.notificationOpenListeners = state.notificationOpenListeners.filter((entry) => entry !== listener)
        }
      })
    },
    bulkAnalysis: {
      pickFolder: vi.fn(async () => state.bulkAnalysisPickedFolder),
      detectImages: vi.fn(async (_folderPath: string) => {
        for (const scanned of state.bulkAnalysisDetectProgress) {
          for (const listener of bulkAnalysisProgressListeners) listener({ scanned })
        }
        return { images: state.bulkAnalysisDetectedImages }
      }),
      onDetectProgress: vi.fn((listener: (payload: { scanned: number }) => void) => {
        bulkAnalysisProgressListeners.add(listener)
        return () => bulkAnalysisProgressListeners.delete(listener)
      }),
      saveTextFile: vi.fn(async (imagePath: string, contents: string) => {
        state.bulkAnalysisSavedTextFiles.push({ imagePath, contents })
      }),
      readThumbnail: vi.fn(async (path: string) => {
        state.bulkAnalysisReadThumbnailCalls.push(path)
        return 'data:image/png;base64,AAAA'
      })
    },

    config: {
      get: vi.fn(async () => redactConfig(state.config)),
      patch: vi.fn(async (patch: Record<string, unknown>) => {
        applyPatch(state.config, patch)
        const redacted = redactConfig(state.config)
        for (const listener of configListeners) listener(redacted)
        return redacted
      }),
      setProviderApiKey: vi.fn(async (provider: string, key: string | null) => {
        const target = state.config.providers[provider]
        if (target) target.api_key = key
        return redactConfig(state.config)
      }),
      onChanged: vi.fn((listener: (config: unknown) => void) => {
        configListeners.add(listener)
        return () => configListeners.delete(listener)
      })
    },
    conversations: {
      list: vi.fn(async () => {
        if (state.conversationsListGate !== null) await state.conversationsListGate
        return state.conversations
      }),
      search: vi.fn(async (query: string) =>
        state.conversations.filter((c) =>
          c.title.toLowerCase().includes(query.toLowerCase())
        )
      ),
      load: vi.fn(async (id: string) => state.messagesById[id] ?? []),
      save: vi.fn(async (chatId: string | null, messages: Message[]) => {
        const id = chatId ?? `conv-${state.conversations.length + 1}`
        state.messagesById[id] = messages
        if (!state.conversations.some((c) => c.id === id)) {
          state.conversations.unshift({
            id,
            folderId: null,
            title: messages.find((m) => m.role === 'user')?.content ?? 'New Chat',
            createdAt: 0,
            modifiedAt: 0,
            pinned: false
          })
        }
        return { id }
      }),
      summary: vi.fn(async (id: string) => state.conversations.filter((c) => c.id === id)),
      rename: vi.fn(async (id: string, title: string) => {
        const target = state.conversations.find((c) => c.id === id)
        if (target) target.title = title
      }),
      delete: vi.fn(async (id: string) => {
        state.conversations = state.conversations.filter((c) => c.id !== id)
      }),
      move: vi.fn(async () => undefined),
      reorder: vi.fn(async () => undefined),
      setPinned: vi.fn(async (id: string, pinned: boolean) => {
        const target = state.conversations.find((c) => c.id === id)
        if (target) target.pinned = pinned
      }),
      stats: vi.fn(async () => ({})),
      snippets: vi.fn(async () => ({}))
    },
    folders: {
      list: vi.fn(async () => state.folders),
      create: vi.fn(async (name: string, parentId: string | null) => {
        const id = `folder-${state.folders.length + 1}`
        state.folders.push({ id, parentId, name, createdAt: 0 })
        return id
      }),
      rename: vi.fn(async () => undefined),
      delete: vi.fn(async () => undefined),
    },
    prompts: {
      load: vi.fn(async () => ({
        predefined: state.predefined,
        custom: state.custom,
        usage: state.usage
      })),
      saveCustom: vi.fn(async (name: string, record: (typeof state.custom)[string]) => {
        state.custom[name] = record
      }),
      deleteCustom: vi.fn(async (name: string) => {
        delete state.custom[name]
      }),
      saveUsage: vi.fn(async (usage: typeof state.usage) => {
        state.usage = usage
      })
    },
    files: {
      pickImages: vi.fn(async () => state.pickedImages),
      pickVideos: vi.fn(async () => state.pickedVideos),
      storeImage: vi.fn(async (sourcePath: string, name: string) => [
        { path: `/temp/${name}`, name }
      ]),
      storeVideo: vi.fn(async (sourcePath: string, name: string) => [
        { path: `/temp/${name}`, name }
      ]),
      deleteUploaded: vi.fn(async () => undefined),
      readAsDataUrl: vi.fn(async (path: string) =>
        /\.(wav|mp3|flac|ogg|opus|m4a|aac)$/u.test(path)
          ? state.audioDataUrl
          : /\.(mp4|webm|mov|mkv|m4v)$/u.test(path)
            ? 'data:video/mp4;base64,AAAA'
            : 'data:image/png;base64,AAAA'
      ),
      deleteTemp: vi.fn(async () => 0),
      deleteAllData: vi.fn(async () => 0),
      saveExport: vi.fn(async (suggestedName: string, contents: string, extension: 'txt' | 'json' | 'md') => {
        state.savedExports.push({ suggestedName, contents, extension })
        return `/tmp/export.${extension}`
      }),
      readImageAsDataUrl: vi.fn(async () => 'data:image/png;base64,AAAA'),
      pathForDroppedFile: vi.fn((file: File) => `/dropped/${file.name}`)
    },
    providers: {
      listModels: vi.fn(async () => state.models),
      startChat: vi.fn(async (request: { runId: string; provider: string; model: string }) => {
        state.startedChats.push(request)
        queueMicrotask(() => {
          for (const chunk of state.scriptedChunks) {
            for (const listener of chatListeners) {
              listener({ kind: 'chunk', runId: request.runId, text: chunk })
            }
          }
          if (!state.hangUntilCancelled) {
            for (const listener of chatListeners) {
              listener({ kind: 'done', runId: request.runId })
            }
          }
        })
      }),
      cancelChat: vi.fn(async (runId: string) => {
        state.cancelledRuns.push(runId)
        for (const listener of chatListeners) listener({ kind: 'cancelled', runId })
      }),
      onChatEvent: vi.fn((listener: (event: ChatEvent) => void) => {
        chatListeners.add(listener)
        return () => chatListeners.delete(listener)
      }),
      runPipeline: vi.fn(async (request: PipelineRequest) => {
        state.pipelineRequests.push(request)
        return state.pipelineResult
      })
    },

    svgGeneration: {
      generate: vi.fn(async (request: { runId: string }) => {
        state.svgGenerateRequests.push(request)
        if (state.svgGenerateHangs) {
          await new Promise<void>((resolve) => {
            svgCancelWaiters.set(request.runId, resolve)
          })
          throw new Error('Generation cancelled')
        }
        if (state.svgGenerateError !== null) throw state.svgGenerateError
        return { svgContent: state.svgGenerateResult }
      }),
      cancel: vi.fn(async (runId: string) => {
        state.svgCancelledRuns.push(runId)
        svgCancelWaiters.get(runId)?.()
        svgCancelWaiters.delete(runId)
      }),
      saveSvg: vi.fn(async (contents: string, suggestedName: string) => {
        state.savedSvgExports.push({ kind: 'svg', suggestedName, payload: contents })
        return state.svgSavePath
      }),
      savePng: vi.fn(async (pngBase64: string, suggestedName: string) => {
        state.savedSvgExports.push({ kind: 'png', suggestedName, payload: pngBase64 })
        return state.svgSavePath
      }),
      saveAnimation: vi.fn(
        async (kind: 'gif' | 'apng', frames: string[], suggestedName: string) => {
          state.savedSvgExports.push({ kind, suggestedName, payload: frames })
          return state.svgSavePath
        }
      ),
      saveVideo: vi.fn(
        async (
          format: 'mp4' | 'mov',
          frames: string[],
          frameRate: number,
          suggestedName: string
        ) => {
          state.savedSvgExports.push({
            kind: format,
            suggestedName,
            payload: { frames, frameRate }
          })
          return state.svgSavePath
        }
      ),
      openInBrowser: vi.fn(async (svgContent: string) => {
        state.svgOpenedInBrowser.push(svgContent)
        return state.svgOpenInBrowserResult
      })
    },
    localEnhancer: {
      catalog: vi.fn(async () => [...state.localEnhancerCatalog]),
      status: vi.fn(async () => state.localEnhancerStatus),
      installState: vi.fn(async () => state.localEnhancerInstallState),
      installRuntime: vi.fn(async () => {
        state.localEnhancerInstallCalls += 1
        for (const frame of state.localEnhancerProgress) {
          state.localEnhancerStatus = frame
          localEnhancerListeners.forEach((listener) => listener(frame))
        }
        if (state.localEnhancerHangs) {
          await new Promise<void>((resolve) => {
            localEnhancerCancelWaiter = resolve
          })
          return state.localEnhancerStatus
        }
        if (state.localEnhancerInstallError !== null) throw state.localEnhancerInstallError
        state.localEnhancerInstallState = {
          ...state.localEnhancerInstallState,
          llamaCppInstalled: true
        }
        return state.localEnhancerStatus
      }),
      load: vi.fn(async (modelId: string) => {
        state.localEnhancerLoadCalls.push(modelId)
        for (const frame of state.localEnhancerProgress) {
          state.localEnhancerStatus = frame
          localEnhancerListeners.forEach((listener) => listener(frame))
        }
        if (state.localEnhancerHangs) {
          await new Promise<void>((resolve) => {
            localEnhancerCancelWaiter = resolve
          })
          return state.localEnhancerStatus
        }
        if (state.localEnhancerLoadError !== null) throw state.localEnhancerLoadError
        state.localEnhancerStatus = {
          ...state.localEnhancerStatus,
          state: 'running',
          statusText: 'Server ready.',
          loadedModelId: modelId,
          serverBaseUrl: 'http://127.0.0.1:8099',
          progress: null
        }
        state.localEnhancerInstallState = {
          ...state.localEnhancerInstallState,
          downloadedModelIds: [
            ...new Set([...state.localEnhancerInstallState.downloadedModelIds, modelId])
          ]
        }
        return state.localEnhancerStatus
      }),
      unload: vi.fn(async () => {
        state.localEnhancerUnloadCalls += 1
        state.localEnhancerStatus = {
          ...state.localEnhancerStatus,
          state: 'idle',
          statusText: 'No model loaded.',
          loadedModelId: null,
          serverBaseUrl: null
        }
        return state.localEnhancerStatus
      }),
      cancel: vi.fn(async () => {
        state.localEnhancerCancelCalls += 1
        state.localEnhancerStatus = {
          ...state.localEnhancerStatus,
          state: 'idle',
          statusText: 'Cancelled.',
          progress: null
        }
        localEnhancerCancelWaiter?.()
        localEnhancerCancelWaiter = null
      }),
      latestBuild: vi.fn(async () => state.localEnhancerLatestBuild),
      applySettings: vi.fn(async () => {
        state.localEnhancerApplyCalls += 1
        return state.localEnhancerStatus
      }),
      chooseStorageFolder: vi.fn(async () => {
        const folder = state.localEnhancerNextStorageFolder
        if (folder === null) return { changed: false, status: state.localEnhancerStatus }
        const target = state.config.providers['local_enhancer']
        if (target) {
          target.local_enhancer_storage_mode = 'custom'
          target.local_enhancer_custom_path = folder
        }
        const redacted = redactConfig(state.config)
        for (const listener of configListeners) listener(redacted)
        state.localEnhancerStatus = { ...state.localEnhancerStatus, storageRoot: folder }
        return { changed: true, status: state.localEnhancerStatus }
      }),
      openStorageFolder: vi.fn(async () => {
        state.localEnhancerOpenStorageCalls += 1
        return { opened: true }
      }),
      onChanged: vi.fn((listener: (status: LocalEnhancerStatusPayload) => void) => {
        localEnhancerListeners.add(listener)
        return () => localEnhancerListeners.delete(listener)
      }),
      modelList: vi.fn(async () => state.localEnhancerModelList),
      downloadModel: vi.fn((modelId: string) => localEnhancerModelAction('download', modelId)),
      cancelModelDownload: vi.fn((modelId: string) => localEnhancerModelAction('cancel', modelId)),
      deleteModel: vi.fn((modelId: string) => localEnhancerModelAction('delete', modelId)),
      hubSearch: vi.fn(async (words: string, sort: string) => {
        state.localEnhancerHubCalls.push(`search:${sort}:${words}`)
        return nextHubPage()
      }),
      hubMore: vi.fn(async () => {
        state.localEnhancerHubCalls.push('more')
        return nextHubPage()
      }),
      hubRepository: vi.fn(async (repository: string) => {
        state.localEnhancerHubCalls.push(`open:${repository}`)
        return answered(state.localEnhancerHubRepository)
      }),
      hubDownload: vi.fn(async (repository: string, choiceId: string) => {
        state.localEnhancerHubCalls.push(`download:${repository}:${choiceId}`)
        const result = await answered(state.localEnhancerHubDownloadResult)
        state.localEnhancerModelList = result.view
        return result
      }),
      hubStop: vi.fn(async () => {
        state.localEnhancerHubCalls.push('stop')
      }),
      hubResume: vi.fn((modelId: string) => localEnhancerHubAction('hubResume', modelId)),
      hubCancel: vi.fn((modelId: string) => localEnhancerHubAction('hubCancel', modelId)),
      hubDelete: vi.fn((modelId: string) => localEnhancerHubAction('hubDelete', modelId)),
      hubOpenPage: vi.fn(async (repository: string) => {
        state.localEnhancerHubCalls.push(`page:${repository}`)
        return { opened: true }
      }),
      onModelsChanged: vi.fn((listener: (view: LocalEnhancerModelList) => void) => {
        localEnhancerModelListeners.add(listener)
        return () => localEnhancerModelListeners.delete(listener)
      }),
      refreshOwnFiles: vi.fn(async () => {
        state.localEnhancerOwnCalls.push('refresh')
        return state.localEnhancerModelList
      }),
      addOwnFolder: vi.fn(async () => {
        state.localEnhancerOwnCalls.push('add')
        const result = state.localEnhancerAddFolderResult
        if (result instanceof Error) throw result
        if (result.own !== undefined) state.localEnhancerModelList = { ...state.localEnhancerModelList, own: result.own }
        return { added: result.added, view: state.localEnhancerModelList }
      }),
      removeOwnFolder: vi.fn(async (folderId: string) => {
        state.localEnhancerOwnCalls.push(`remove:${folderId}`)
        const own = state.localEnhancerModelList.own
        state.localEnhancerModelList = {
          ...state.localEnhancerModelList,
          own: {
            ...own,
            folders: own.folders.filter((folder) => folder.id !== folderId),
            files: own.files.filter((file) => file.folderId !== folderId)
          }
        }
        return state.localEnhancerModelList
      }),
      openOwnFolder: vi.fn(async (folderId: string) => {
        state.localEnhancerOwnCalls.push(`open:${folderId}`)
        return { opened: true }
      }),
      setLmStudioFiles: vi.fn(async (on: boolean) => {
        state.localEnhancerOwnCalls.push(`lmstudio:${on ? 'on' : 'off'}`)
        const own = state.localEnhancerModelList.own
        state.localEnhancerModelList = {
          ...state.localEnhancerModelList,
          own: {
            ...own,
            lmStudio: on,
            folders: own.folders.map((folder) => (folder.kind === 'lmstudio' ? { ...folder, state: on ? 'notFound' : 'off' } : folder))
          }
        }
        return state.localEnhancerModelList
      })
    },

    universalPrompts: {
      load: vi.fn(async () => {
        if (state.universalPromptsError !== null) throw state.universalPromptsError
        return state.universalData
      })
    },

    promptLibrary: {
      loadFavorites: vi.fn(async () => [...state.promptLibraryFavorites]),
      saveFavorites: vi.fn(async (ids: string[]) => {
        state.promptLibraryFavorites = [...ids]
      }),
      saveMedia: vi.fn(async () => '/saved/library-media.jpg'),
    },

    storage: {
      summary: vi.fn(async () => {
        state.storageSummaryCalls += 1
        if (state.storageSummaryFails) throw new Error('walk failed')
        return structuredClone(state.storageSummary)
      }),
      openFolder: vi.fn(async (target: StorageOpenTarget) => {
        state.storageOpened.push(target)
        return { opened: true, error: null }
      }),
      chooseSaveFolder: vi.fn(async () => {
        const folder = state.storageNextSaveFolder
        if (folder === null) return { folder: state.config.default_save_folder, changed: false }
        state.config.default_save_folder = folder
        const redacted = redactConfig(state.config)
        for (const listener of configListeners) listener(redacted)
        return { folder, changed: true }
      }),
      exportSettings: vi.fn(async () => {
        state.settingsExportCalls += 1
        if (state.settingsExport === null) throw new Error('write failed')
        return structuredClone(state.settingsExport)
      }),
      previewSettingsImport: vi.fn(async () => {
        if (state.settingsImportPreview === null) throw new Error('read failed')
        return structuredClone(state.settingsImportPreview)
      }),
      applySettingsImport: vi.fn(async (token: string) => {
        state.settingsImportApplied.push(token)
        Object.assign(state.config, structuredClone(state.settingsImportPatch))
        const redacted = redactConfig(state.config)
        for (const listener of configListeners) listener(redacted)
        return { status: 'applied' as const, changed: Object.keys(state.settingsImportPatch).length, config: redacted }
      }),
      discardSettingsImport: vi.fn(async () => {
        state.settingsImportDiscarded += 1
      }),
      resetSettings: vi.fn(async () => {
        state.settingsResetCalls += 1
        Object.assign(state.config, structuredClone(state.settingsResetPatch))
        const redacted = redactConfig(state.config)
        for (const listener of configListeners) listener(redacted)
        return { changed: Object.keys(state.settingsResetPatch).length, config: redacted }
      })
    },

    shell: {
      openExternal: vi.fn(async (url: string) => {
        state.openedUrls.push(url)
        return null
      }),
    }
  }

  // The bridge is `contextBridge`-installed in production; assigning it here is
  // the test-only equivalent.
  ;(globalThis as unknown as { window: Window }).window.api =
    api as unknown as Window['api']

  return state
}
