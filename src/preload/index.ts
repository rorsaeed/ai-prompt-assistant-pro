import { contextBridge, ipcRenderer, webUtils } from 'electron'

import type { HubSort } from '@shared/hugging-face-models'
import { IPC, type LoginItemStatus, type WorkDoneReport, type TestNotificationResult, type NotificationOpen, type DetectProgressPayload, type ConfigPatch, type PromptsLoadResult, type ChatStartRequest, type ChatEvent, type PipelineRequest, type PipelineResult, type SvgGenerateRequest, type SvgGenerateResult, type LocalEnhancerStatusPayload, type LocalEnhancerInstallState, type LocalEnhancerChooseStorageFolderResult, type LocalEnhancerOpenStorageFolderResult, type LocalEnhancerModelList, type LocalEnhancerAddOwnFolderResult, type LocalEnhancerHubPage, type LocalEnhancerHubRepository, type LocalEnhancerHubDownloadResult, type StorageSummary, type StorageOpenTarget, type StorageOpenResult, type StorageChooseSaveFolderResult, type SettingsExportResult, type SettingsImportPreview, type SettingsImportResult, type SettingsResetResult } from '@shared/ipc'

import type { LocalEnhancerCatalogModel } from '@shared/local-enhancer-models'

import type {
  Attachment,
  ChatConversationStats,
  Conversation,
  Folder,

  Message,
  ModelInfo,
  SystemPromptRecord,
  SystemPromptUsage,
  UniversalPromptData,

} from '@shared/models'
import type { RedactedConfig } from '@shared/config'

/**
 * The only place `contextBridge.exposeInMainWorld` runs.
 *
 * forbids exposing `ipcRenderer` itself, a generic
 * `invoke(channel,...)`, `require`/`fs`/`child_process`/`path`, a raw SQL
 * channel, or an arbitrary-URL fetch channel. Everything below is a named
 * domain method, and the surface is deliberately kept in this one file so the
 * allow-list stays auditable in a single diff.
 */

/**
 * `ipcRenderer.invoke` does not reject with the error MAIN threw. It rejects
 * with a *new* Error whose message is
 * `Error invoking remote method '<channel>': <thrown.toString>`, and that
 * whole string is what the studios put in their error cards — and what
 * `image_generations.error_message` / `video_generations.error_message` persist,
 * so it survives a restart.
 *
 * The Dart shows `e.toString` on the `Exception` the service threw, i.e. the
 * ladder's own text under a `Exception: ` prefix. Reproducing Dart's prefix
 * would be copying a wart from a framework this port does not use; what matters
 * is that the carefully-ported message reaches the user intact, so the transport
 * frame is removed and the domain message is re-thrown as a real Error.
 *
 * Only the leading frame is stripped. A message that legitimately contains
 * `Error: ` further in — `OpenAI video generation failed: Error: …` — keeps it.
 */
const IPC_ERROR_FRAME = /^Error invoking remote method '[^']*':\s*(?:[\w$]*Error:\s*)?/

function unwrapIpcError(cause: unknown): Error {
  if (!(cause instanceof Error)) return new Error(String(cause))
  const stripped = cause.message.replace(IPC_ERROR_FRAME, '')
  if (stripped === cause.message) return cause
  const error = new Error(stripped)
  error.stack = cause.stack
  return error
}

async function invoke<T>(channel: string, arg?: unknown): Promise<T> {
  try {
    return (await ipcRenderer.invoke(channel, arg)) as T
  } catch (cause) {
    throw unwrapIpcError(cause)
  }
}

const api = {
  window: {
    minimize: (): Promise<void> => invoke(IPC.windowMinimize),
    toggleMaximize: (): Promise<boolean> => invoke(IPC.windowToggleMaximize),
    close: (): Promise<void> => invoke(IPC.windowClose),
    isMaximized: (): Promise<boolean> => invoke(IPC.windowIsMaximized),
    onMaximizeChanged: (listener: (maximized: boolean) => void): (() => void) => {
      const handler = (_event: unknown, maximized: boolean): void => listener(maximized)
      ipcRenderer.on(IPC.windowMaximizeChanged, handler)
      return () => ipcRenderer.removeListener(IPC.windowMaximizeChanged, handler)
    }
  },

  app: {
    version: (): Promise<string> => invoke(IPC.appVersion),
    /** "Start with Windows" — whether it is offered here, and whether it is on. */
    loginItem: (): Promise<LoginItemStatus> => invoke(IPC.appLoginItem),
    setLoginItem: (openAtLogin: boolean): Promise<LoginItemStatus> => invoke(IPC.appSetLoginItem, openAtLogin),
    /** The renderer's own long work finished — a kind and an outcome, never text. */
    notifyWorkDone: (report: WorkDoneReport): Promise<void> => invoke(IPC.appNotifyWorkDone, report),
    /** Shows one notification now. */
    testNotification: (): Promise<TestNotificationResult> => invoke(IPC.appTestNotification),
    /** A clicked notification's tab (and conversation), to open. */
    onNotificationOpen: (listener: (target: NotificationOpen) => void): (() => void) => {
      const handler = (_event: unknown, target: NotificationOpen): void => listener(target)
      ipcRenderer.on(IPC.appNotificationOpen, handler)
      return () => ipcRenderer.removeListener(IPC.appNotificationOpen, handler)
    }
  },

  /**
   * Bulk Analysis. The folder picker, the recursive scan and its progress
   * push, the sibling `.txt` writer, and a thumbnail reader for the results
   * grid — none of which the renderer can reach on its own.
   */
  bulkAnalysis: {
    pickFolder: (): Promise<string | null> => invoke(IPC.bulkAnalysisPickFolder),
    detectImages: (folderPath: string): Promise<{ images: string[] }> =>
      invoke(IPC.bulkAnalysisDetectImages, { folderPath }),
    onDetectProgress: (listener: (payload: DetectProgressPayload) => void): (() => void) => {
      const handler = (_event: unknown, payload: DetectProgressPayload): void => listener(payload)
      ipcRenderer.on(IPC.bulkAnalysisDetectProgress, handler)
      return () => ipcRenderer.removeListener(IPC.bulkAnalysisDetectProgress, handler)
    },
    saveTextFile: (imagePath: string, contents: string): Promise<void> =>
      invoke(IPC.bulkAnalysisSaveTextFile, { imagePath, contents }),
    readThumbnail: (path: string): Promise<string | null> =>
      invoke(IPC.bulkAnalysisReadThumbnail, path)
  },

  config: {
    get: (): Promise<RedactedConfig> => invoke(IPC.configGet),
    patch: (patch: ConfigPatch): Promise<RedactedConfig> => invoke(IPC.configPatch, patch),
    setProviderApiKey: (provider: string, key: string | null): Promise<RedactedConfig> =>
      invoke(IPC.configSetProviderApiKey, { provider, key }),
    onChanged: (listener: (config: RedactedConfig) => void): (() => void) => {
      const handler = (_event: unknown, config: RedactedConfig): void => listener(config)
      ipcRenderer.on(IPC.configChanged, handler)
      return () => ipcRenderer.removeListener(IPC.configChanged, handler)
    }
  },

  conversations: {
    list: (): Promise<Conversation[]> => invoke(IPC.convList),
    search: (query: string): Promise<Conversation[]> => invoke(IPC.convSearch, query),
    load: (id: string): Promise<Message[]> => invoke(IPC.convLoad, id),
    save: (chatId: string | null, messages: Message[]): Promise<{ id: string }> =>
      invoke(IPC.convSave, { chatId, messages }),
    summary: (id: string): Promise<Conversation[]> => invoke(IPC.convSummary, id),
    rename: (id: string, title: string): Promise<void> =>
      invoke(IPC.convRename, { id, title }),
    delete: (id: string): Promise<void> => invoke(IPC.convDelete, id),
    move: (id: string, folderId: string | null): Promise<void> =>
      invoke(IPC.convMove, { id, folderId }),
    reorder: (orderedIds: string[], folderId: string | null): Promise<void> =>
      invoke(IPC.convReorder, { orderedIds, folderId }),
    setPinned: (id: string, pinned: boolean): Promise<void> =>
      invoke(IPC.convSetPinned, { id, pinned }),
    stats: (): Promise<Record<string, ChatConversationStats>> => invoke(IPC.convStats),
    snippets: (query: string): Promise<Record<string, string>> =>
      invoke(IPC.convSnippets, query)
  },

  folders: {
    list: (): Promise<Folder[]> => invoke(IPC.folderList),
    create: (name: string, parentId: string | null): Promise<string> =>
      invoke(IPC.folderCreate, { name, parentId }),
    rename: (id: string, name: string): Promise<void> =>
      invoke(IPC.folderRename, { id, name }),
    delete: (id: string, deleteContents: boolean): Promise<void> =>
      invoke(IPC.folderDelete, { id, deleteContents })
  },

  prompts: {
    load: (): Promise<PromptsLoadResult> => invoke(IPC.promptsLoad),
    saveCustom: (name: string, record: SystemPromptRecord): Promise<void> =>
      invoke(IPC.promptsSaveCustom, { name, record }),
    deleteCustom: (name: string): Promise<void> => invoke(IPC.promptsDeleteCustom, name),
    saveUsage: (usage: SystemPromptUsage): Promise<void> =>
      invoke(IPC.promptsSaveUsage, usage)
  },
  files: {
    pickImages: (options?: { multiple: boolean }): Promise<Attachment[]> =>
      invoke(IPC.filesPickImages, options),
    pickVideos: (options?: { multiple: boolean }): Promise<Attachment[]> =>
      invoke(IPC.filesPickVideos, options),
    storeImage: (sourcePath: string, name: string): Promise<Attachment[]> =>
      invoke(IPC.filesStoreImage, { sourcePath, name }),
    storeVideo: (sourcePath: string, name: string): Promise<Attachment[]> =>
      invoke(IPC.filesStoreVideo, { sourcePath, name }),

    deleteUploaded: (path: string): Promise<void> => invoke(IPC.filesDeleteUploaded, path),
    readAsDataUrl: (path: string): Promise<string | null> =>
      invoke(IPC.filesReadAsDataUrl, path),
    deleteTemp: (): Promise<number> => invoke(IPC.filesDeleteTemp),
    deleteAllData: (): Promise<number> => invoke(IPC.filesDeleteAllData),
    saveExport: (
      suggestedName: string,
      contents: string,
      extension: 'txt' | 'json' | 'md'
    ): Promise<string | null> =>
      invoke(IPC.filesSaveExport, { suggestedName, contents, extension }),
    readImageAsDataUrl: (path: string): Promise<string | null> =>
      invoke(IPC.filesReadImageAsDataUrl, path),

    /**
     * the renderer detects the drop and resolves the path via
     * `webUtils.getPathForFile`; MAIN does the reading. This returns a path, not
     * file contents, and grants no filesystem access of its own.
     */
    pathForDroppedFile: (file: File): string => webUtils.getPathForFile(file)
  },

  providers: {
    listModels: (provider: string): Promise<ModelInfo[]> =>
      invoke(IPC.providerListModels, { provider }),
    startChat: (request: ChatStartRequest): Promise<void> =>
      invoke(IPC.providerChatStart, request),
    cancelChat: (runId: string): Promise<void> => invoke(IPC.providerChatCancel, runId),
    onChatEvent: (listener: (event: ChatEvent) => void): (() => void) => {
      const handler = (_event: unknown, payload: ChatEvent): void => listener(payload)
      ipcRenderer.on(IPC.providerChatEvent, handler)
      return () => ipcRenderer.removeListener(IPC.providerChatEvent, handler)
    },
    runPipeline: (request: PipelineRequest): Promise<PipelineResult> =>
      invoke(IPC.providerPipeline, request)
  },

  /**
   * SVG Studio. Generation plus the five exports, all of which need either a
   * save dialog, a subprocess, or an image encoder — none of which the renderer
   * has. Frames cross as base64 PNGs, the shape `_captureAnimationFrames`
   * already produces; `format` on the video call is a discriminant, never an
   * FFmpeg argument list.
   */
  svgGeneration: {
    generate: (request: SvgGenerateRequest): Promise<SvgGenerateResult> =>
      invoke(IPC.svgGenerate, request),
    cancel: (runId: string): Promise<void> => invoke(IPC.svgGenerateCancel, runId),
    saveSvg: (contents: string, suggestedName: string): Promise<string | null> =>
      invoke(IPC.svgSaveSvg, { contents, suggestedName }),
    savePng: (pngBase64: string, suggestedName: string): Promise<string | null> =>
      invoke(IPC.svgSavePng, { pngBase64, suggestedName }),
    saveAnimation: (
      kind: 'gif' | 'apng',
      frames: string[],
      suggestedName: string
    ): Promise<string | null> =>
      invoke(IPC.svgSaveAnimation, { kind, frames, suggestedName }),
    saveVideo: (
      format: 'mp4' | 'mov',
      frames: string[],
      frameRate: number,
      suggestedName: string
    ): Promise<string | null> =>
      invoke(IPC.svgSaveVideo, { format, frames, frameRate, suggestedName }),
    openInBrowser: (svgContent: string): Promise<boolean> =>
      invoke(IPC.svgOpenInBrowser, { svgContent })
  },

  /**
   * The Local Enhancer runtime — llama.cpp, the GGUF weights and the
   * `llama-server` subprocess, driven by the install and download dialogs and
   * by the Local Enhancer settings screen.
   *
   * Note what is *not* here. There is no method that takes a path, a URL, an
   * argument vector or an executable name. `load` takes one of seven catalogue
   * ids and MAIN decides everything else; a custom storage directory reaches
   * the runtime by being written to `config.json` and re-read by
   * `applySettings`, never by crossing the bridge as a string.
   */
  localEnhancer: {
    catalog: (): Promise<LocalEnhancerCatalogModel[]> => invoke(IPC.localEnhancerCatalog),
    status: (): Promise<LocalEnhancerStatusPayload> => invoke(IPC.localEnhancerStatus),
    installState: (): Promise<LocalEnhancerInstallState> =>
      invoke(IPC.localEnhancerInstallState),
    installRuntime: (): Promise<LocalEnhancerStatusPayload> =>
      invoke(IPC.localEnhancerInstallRuntime),
    load: (modelId: string): Promise<LocalEnhancerStatusPayload> =>
      invoke(IPC.localEnhancerLoad, { modelId }),
    unload: (): Promise<LocalEnhancerStatusPayload> => invoke(IPC.localEnhancerUnload),
    cancel: (): Promise<void> => invoke(IPC.localEnhancerCancel),
    latestBuild: (): Promise<string> => invoke(IPC.localEnhancerLatestBuild),
    applySettings: (): Promise<LocalEnhancerStatusPayload> =>
      invoke(IPC.localEnhancerApplySettings),
    /** MAIN's own folder dialog; the pick is stored as a custom root and applied. */
    chooseStorageFolder: (): Promise<LocalEnhancerChooseStorageFolderResult> =>
      invoke(IPC.localEnhancerChooseStorageFolder),
    /** Opens the root MAIN resolved, in Explorer. */
    openStorageFolder: (): Promise<LocalEnhancerOpenStorageFolderResult> =>
      invoke(IPC.localEnhancerOpenStorageFolder),
    onChanged: (listener: (status: LocalEnhancerStatusPayload) => void): (() => void) => {
      const handler = (_event: unknown, status: LocalEnhancerStatusPayload): void =>
        listener(status)
      ipcRenderer.on(IPC.localEnhancerChanged, handler)
      return () => ipcRenderer.removeListener(IPC.localEnhancerChanged, handler)
    },
    /** The model list — every model's state on this computer, read with no network. */
    modelList: (): Promise<LocalEnhancerModelList> => invoke(IPC.localEnhancerModelList),

    /** Queues a model's download behind the one that runs; answers at once. */
    downloadModel: (modelId: string): Promise<LocalEnhancerModelList> =>
      invoke(IPC.localEnhancerDownloadModel, { modelId }),
    cancelModelDownload: (modelId: string): Promise<LocalEnhancerModelList> =>
      invoke(IPC.localEnhancerCancelModelDownload, { modelId }),
    /** Removes only that model's own files; refused while it is in use, downloading or waiting. */
    deleteModel: (modelId: string): Promise<LocalEnhancerModelList> =>
      invoke(IPC.localEnhancerDeleteModel, { modelId }),
    onModelsChanged: (listener: (view: LocalEnhancerModelList) => void): (() => void) => {
      const handler = (_event: unknown, view: LocalEnhancerModelList): void => listener(view)
      ipcRenderer.on(IPC.localEnhancerModelsChanged, handler)
      return () => ipcRenderer.removeListener(IPC.localEnhancerModelsChanged, handler)
    },

    /** Every folder of the user's own GGUF files walked again; answers when the walk ends. */
    refreshOwnFiles: (): Promise<LocalEnhancerModelList> => invoke(IPC.localEnhancerRefreshOwnFiles),
    /** A folder chosen in MAIN's own dialog joins the list (no path crosses the bridge). */
    addOwnFolder: (): Promise<LocalEnhancerAddOwnFolderResult> => invoke(IPC.localEnhancerAddOwnFolder),
    /** A folder the user added leaves the list; nothing in it is touched. */
    removeOwnFolder: (folderId: string): Promise<LocalEnhancerModelList> =>
      invoke(IPC.localEnhancerRemoveOwnFolder, { folderId }),
    openOwnFolder: (folderId: string): Promise<{ opened: boolean }> => invoke(IPC.localEnhancerOpenOwnFolder, { folderId }),
    /** LM Studio's switch: whether its model folder is read. */
    setLmStudioFiles: (on: boolean): Promise<LocalEnhancerModelList> => invoke(IPC.localEnhancerSetLmStudioFiles, { on }),
    // The search of Hugging Face. MAIN alone asks it; what goes in is words, a repository's name or an id it gave.
    hubSearch: (words: string, sort: HubSort): Promise<LocalEnhancerHubPage> => invoke(IPC.localEnhancerHubSearch, { words, sort }),
    /** The next page of the last search. */
    hubMore: (): Promise<LocalEnhancerHubPage> => invoke(IPC.localEnhancerHubMore),
    hubRepository: (repository: string): Promise<LocalEnhancerHubRepository> => invoke(IPC.localEnhancerHubRepository, { repository }),
    /** Checks a choice of the repository opened last, pins it and queues it. */
    hubDownload: (repository: string, choiceId: string): Promise<LocalEnhancerHubDownloadResult> =>
      invoke(IPC.localEnhancerHubDownload, { repository, choiceId }),
    /** Stops what the search is reading or checking; a download goes on. */
    hubStop: (): Promise<void> => invoke(IPC.localEnhancerHubStop),
    hubResume: (modelId: string): Promise<LocalEnhancerModelList> => invoke(IPC.localEnhancerHubResume, { modelId }),
    hubCancel: (modelId: string): Promise<LocalEnhancerModelList> => invoke(IPC.localEnhancerHubCancel, { modelId }),
    hubDelete: (modelId: string): Promise<LocalEnhancerModelList> => invoke(IPC.localEnhancerHubDelete, { modelId }),
    /** The repository's page, in the browser. */
    hubOpenPage: (repository: string): Promise<{ opened: boolean }> => invoke(IPC.localEnhancerHubOpenPage, { repository })
  },
  universalPrompts: {
    load: (): Promise<UniversalPromptData> => invoke(IPC.universalPromptsLoad)
  },

  promptLibrary: {
    loadFavorites: (): Promise<string[]> => invoke(IPC.promptLibraryLoadFavorites),
    saveFavorites: (ids: string[]): Promise<void> =>
      invoke(IPC.promptLibrarySaveFavorites, ids),
    saveMedia: (url: string): Promise<string | null> =>
      invoke(IPC.promptLibrarySaveMedia, { url })
  },

  /**
   * The Storage & data section. A folder id from the fixed list, never a path; the
   * default save folder is chosen in MAIN's own dialog.
   */
  storage: {
    summary: (): Promise<StorageSummary> => invoke(IPC.storageSummary),
    openFolder: (target: StorageOpenTarget): Promise<StorageOpenResult> => invoke(IPC.storageOpenFolder, target),
    chooseSaveFolder: (): Promise<StorageChooseSaveFolderResult> => invoke(IPC.storageChooseSaveFolder),
    // The settings file. MAIN shows its own dialogs; no path crosses the bridge.
    exportSettings: (): Promise<SettingsExportResult> => invoke(IPC.storageExportSettings),
    previewSettingsImport: (): Promise<SettingsImportPreview> => invoke(IPC.storagePreviewSettingsImport),
    applySettingsImport: (token: string): Promise<SettingsImportResult> =>
      invoke(IPC.storageApplySettingsImport, { token }),
    discardSettingsImport: (): Promise<void> => invoke(IPC.storageDiscardSettingsImport),
    resetSettings: (): Promise<SettingsResetResult> => invoke(IPC.storageResetSettings)
  },

  shell: {
    openExternal: (url: string): Promise<null> => invoke(IPC.shellOpenExternal, { url })
  }
} as const

export type AppBridge = typeof api

contextBridge.exposeInMainWorld('api', api)
