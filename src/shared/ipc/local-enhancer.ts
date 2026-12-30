import { z } from 'zod'
import { LLAMA_CPP_BACKENDS } from '../local-enhancer'
import { HUGGING_FACE_REPOSITORY, LOCAL_ENHANCER_CATALOG_ID, LOCAL_ENHANCER_CATALOG_STATUSES } from '../local-enhancer-catalog'
import { HUB_CARD_FITS, HUB_QUERY_MAX_CHARS, HUB_SORTS } from '../hugging-face-models'

import {
  LOCAL_ENHANCER_OWN_FILE_ID,
  LOCAL_ENHANCER_OWN_FOLDER_ID,
  LOCAL_ENHANCER_OWN_FOLDER_KINDS,
  LOCAL_ENHANCER_OWN_FOLDER_STATES
} from '../local-enhancer-own-files'

/**
 * The Local Enhancer runtime — llama.cpp install, model downloads and the
 * `llama-server` subprocess — plus its `localEnhancer:changed` push.
 *
 * The renderer's entire vocabulary here is a **catalogue model id**. There is no
 * channel that accepts a path, a URL, an argument vector or an executable name:
 * MAIN decides all four. The id is a bounded string of the
 * catalogue's shape (`localEnhancerModelIdSchema`): Zod refuses a path, a URL or
 * anything that is no id, and MAIN refuses an id the catalogue in use does not
 * list, before anything is downloaded or started.
 */
export const LOCAL_ENHANCER_CHANNELS = {
  localEnhancerCatalog: 'localEnhancer:catalog',
  localEnhancerStatus: 'localEnhancer:status',
  localEnhancerInstallState: 'localEnhancer:installState',
  localEnhancerInstallRuntime: 'localEnhancer:installRuntime',
  localEnhancerLoad: 'localEnhancer:load',
  localEnhancerUnload: 'localEnhancer:unload',
  localEnhancerCancel: 'localEnhancer:cancel',
  localEnhancerLatestBuild: 'localEnhancer:latestBuild',
  localEnhancerApplySettings: 'localEnhancer:applySettings',
  // The storage location's two intent-only actions. MAIN shows its own folder dialog
  // and opens its own resolved root; no path crosses the bridge in either direction but the
  // root MAIN already reports in the status.
  localEnhancerChooseStorageFolder: 'localEnhancer:chooseStorageFolder',
  localEnhancerOpenStorageFolder: 'localEnhancer:openStorageFolder',
  localEnhancerChanged: 'localEnhancer:changed',
  // The model list. Every one takes a catalogue model id MAIN lists, or nothing; the view names no path.
  localEnhancerModelList: 'localEnhancer:modelList',
  localEnhancerDownloadModel: 'localEnhancer:downloadModel',
  localEnhancerCancelModelDownload: 'localEnhancer:cancelModelDownload',
  localEnhancerDeleteModel: 'localEnhancer:deleteModel',
  localEnhancerModelsChanged: 'localEnhancer:modelsChanged',
  // The drive the models are on and what they take of it, by drive's name only; read on request.
  // The user's own GGUF files. Each takes nothing, a folder id MAIN listed, or a boolean; a folder is
  // added only through MAIN's own dialog, and the list names no file's path.
  localEnhancerRefreshOwnFiles: 'localEnhancer:refreshOwnFiles',
  localEnhancerAddOwnFolder: 'localEnhancer:addOwnFolder',
  localEnhancerRemoveOwnFolder: 'localEnhancer:removeOwnFolder',
  localEnhancerOpenOwnFolder: 'localEnhancer:openOwnFolder',
  localEnhancerSetLmStudioFiles: 'localEnhancer:setLmStudioFiles',
  // The search of Hugging Face. In go the words, a repository's `owner/name`, and ids MAIN gave; out come names,
  // sizes and states. No address, path, commit or hash crosses either way.
  localEnhancerHubSearch: 'localEnhancer:hubSearch',
  localEnhancerHubMore: 'localEnhancer:hubMore',
  localEnhancerHubRepository: 'localEnhancer:hubRepository',
  localEnhancerHubDownload: 'localEnhancer:hubDownload',
  localEnhancerHubStop: 'localEnhancer:hubStop',
  localEnhancerHubResume: 'localEnhancer:hubResume',
  localEnhancerHubCancel: 'localEnhancer:hubCancel',
  localEnhancerHubDelete: 'localEnhancer:hubDelete',
  localEnhancerHubOpenPage: 'localEnhancer:hubOpenPage',
} as const

/** The longest model id the bridge carries. */
export const LOCAL_ENHANCER_MODEL_ID_MAX = 64

/**
 * A Built-in AI · Text model id: a catalogue id (snake_case: no separator, colon or dot). opened it from
 * the seven-way enum; whether MAIN lists it is MAIN's own check (`localEnhancerModelProblem`), extended to the
 * user's own files' `own:<16 hex>` ids.
 */
export const localEnhancerCatalogModelIdSchema = z.string().max(LOCAL_ENHANCER_MODEL_ID_MAX).regex(LOCAL_ENHANCER_CATALOG_ID)

/**
 * A Built-in AI · Text model id a load or the choice takes: a catalogue id, or an own file's
 * `own:<16 hex>` (a hash, never a path). MAIN refuses an own id it does not list, in its own words.
 */
export const localEnhancerModelIdSchema = z.union([
  localEnhancerCatalogModelIdSchema,
  z.string().max(LOCAL_ENHANCER_MODEL_ID_MAX).regex(LOCAL_ENHANCER_OWN_FILE_ID)
])

export const localEnhancerStatusSchema = z.object({
  state: z.enum(['idle', 'preparing', 'running', 'error']),
  statusText: z.string(),
  loadedModelId: z.string().nullable(),
  serverBaseUrl: z.string().nullable(),
  llamaBuild: z.string(),
  storageRoot: z.string(),
  /** How much of the file being downloaded has arrived, 0 to 100; null when that is not known. */
  progress: z.number().min(0).max(100).nullable(),
  /**
   * The revision of Built-in AI · Text's catalogue in use (null: the seven's, before MAIN read one). When
   * it changes, the renderer reads the catalogue again, so every picker follows a newer copy the model list read.
   * Optional so a status from before it (a test's fixture) still reads.
   */
  catalogRevision: z.number().int().nullable().optional()
})

export type LocalEnhancerStatusPayload = z.infer<typeof localEnhancerStatusSchema>

/**
 * A model of the catalogue in use (`LocalEnhancerCatalogModel`). The seven fields it had before keep
 * their names; the rest are what the model list and the dialogs show of it. Names and descriptions are third-party
 * text, shown as plain text.
 */
export const localEnhancerModelSpecSchema = z.object({
  id: z.string(),
  label: z.string(),
  supportsImage: z.boolean(),
  supportsVideo: z.boolean(),
  supportsThinking: z.boolean(),
  supportsThinkingToggle: z.boolean(),
  contextLength: z.number(),
  description: z.string(),
  status: z.enum(LOCAL_ENHANCER_CATALOG_STATUSES),
  legacy: z.boolean(),
  downloadable: z.boolean(),
  totalBytes: z.number().int().nonnegative(),
  memoryGb: z.number().nullable(),
  minBuild: z.string(),
  tested: z.boolean(),
  supportsAudio: z.boolean(),
  reasoningEfforts: z.array(z.string())
})

/** `localEnhancer:catalog`: the catalogue in use, its models in its order (the seven first). */
export const localEnhancerCatalogSchema = z.array(localEnhancerModelSpecSchema)

/** What the install/download dialog needs to render, without touching disk. */
export const localEnhancerInstallStateSchema = z.object({
  llamaCppInstalled: z.boolean(),
  llamaBuild: z.string(),
  /** The backend the build is installed for (chosen, else detected), and the one this computer has. */
  llamaBackend: z.enum(LLAMA_CPP_BACKENDS),
  detectedBackend: z.enum(LLAMA_CPP_BACKENDS),
  storageRoot: z.string(),
  downloadedModelIds: z.array(z.string())
})

export type LocalEnhancerInstallState = z.infer<typeof localEnhancerInstallStateSchema>

export const localEnhancerLoadSchema = z.object({ modelId: localEnhancerModelIdSchema })

/** `localEnhancer.chooseStorageFolder`: whether a folder was picked, and the status after. */
export const localEnhancerChooseStorageFolderResultSchema = z.object({
  changed: z.boolean(),
  status: localEnhancerStatusSchema
})
export type LocalEnhancerChooseStorageFolderResult = z.infer<
  typeof localEnhancerChooseStorageFolderResultSchema
>

/** `localEnhancer.openStorageFolder`: `failed` when Explorer would not open it. */
export const localEnhancerOpenStorageFolderResultSchema = z.object({
  opened: z.boolean()
})
export type LocalEnhancerOpenStorageFolderResult = z.infer<
  typeof localEnhancerOpenStorageFolderResultSchema
>

/**
 * One model's state in the model list, as MAIN reads it from the disk and its queue:
 * - `downloaded`: every file is here (the one rule a load reads); `partial`: some are, a file is missing;
 *   `missing`: none is; `downloading` / `waiting`: the queue's.
 * `fits` is whether the drive has room for what it still lacks; `needsBuild` the llama.cpp build it needs when the one
 * in use is older; `inUse` whether the server holds it; `failure` the app's sentence for its last failed download.
 */
export const localEnhancerModelEntryStateSchema = z.object({
  id: z.string(),
  state: z.enum(['downloaded', 'partial', 'missing', 'downloading', 'waiting']),
  receivedBytes: z.number().nonnegative(),
  checking: z.boolean(),
  bytesOnDisk: z.number().nonnegative(),
  missingBytes: z.number().nonnegative(),
  filesOnDisk: z.number().int().nonnegative(),
  files: z.number().int().nonnegative(),
  fits: z.boolean(),
  needsBuild: z.string().nullable(),
  inUse: z.boolean(),
  failure: z.string().nullable()
})
export type LocalEnhancerModelEntryState = z.infer<typeof localEnhancerModelEntryStateSchema>

/**
 * `localEnhancer:modelList`, `:checkCatalog`, the three actions and the `localEnhancer:modelsChanged` push: every
 * model's state, the drive's free space (read on request; null when it does not answer or is not read), the build in
 * use, and how the catalogue in use was read (`checkedAt` and `failed` of the published copy's last read; `readable`
 * false where this launch never reads it).
 */
/**
 * An own file as the model list shows it. Its name and file name are the header's and the disk's (plain
 * text, third-party); no field names where it is. `confirmed` is what the running server said once it was loaded
 * (`GET /props`), kept for the session.
 */
export const localEnhancerOwnFileStateSchema = z.object({
  id: z.string().regex(LOCAL_ENHANCER_OWN_FILE_ID),
  name: z.string(),
  fileName: z.string(),
  folderId: z.string().regex(LOCAL_ENHANCER_OWN_FOLDER_ID),
  folderKind: z.enum(LOCAL_ENHANCER_OWN_FOLDER_KINDS),
  bytes: z.number().nonnegative(),
  parts: z.number().int().positive(),
  architecture: z.string().nullable(),
  quantisation: z.string().nullable(),
  trainedContext: z.number().int().nonnegative(),
  contextLength: z.number().int().positive(),
  projector: z.boolean(),
  pairing: z.enum(['paired', 'none', 'ambiguous']),
  thinkingSwitch: z.boolean(),
  inUse: z.boolean(),
  confirmed: z
    .object({
      contextLength: z.number().int().positive().nullable(),
      vision: z.boolean(),
      audio: z.boolean(),
      picturesOff: z.boolean()
    })
    .nullable()
})
export type LocalEnhancerOwnFileState = z.infer<typeof localEnhancerOwnFileStateSchema>

/**
 * A folder the own files are read from: the app's own, one the user added, LM Studio's. `where` is the
 * folder as text to show (the user's own choice, or LM Studio's), never a file's path; `problems` name a file by its
 * name with the app's words for why it is not offered.
 */
export const localEnhancerOwnFolderStateSchema = z.object({
  id: z.string().regex(LOCAL_ENHANCER_OWN_FOLDER_ID),
  kind: z.enum(LOCAL_ENHANCER_OWN_FOLDER_KINDS),
  where: z.string().nullable(),
  state: z.enum(LOCAL_ENHANCER_OWN_FOLDER_STATES),
  models: z.number().int().nonnegative(),
  skipped: z.number().int().nonnegative(),
  problems: z.array(z.object({ fileName: z.string(), line: z.string() })),
  moreProblems: z.number().int().nonnegative(),
  truncated: z.boolean()
})
export type LocalEnhancerOwnFolderStateView = z.infer<typeof localEnhancerOwnFolderStateSchema>

export const localEnhancerOwnFilesSchema = z.object({
  walking: z.boolean(),
  walkedAt: z.number().nullable(),
  files: z.array(localEnhancerOwnFileStateSchema),
  folders: z.array(localEnhancerOwnFolderStateSchema),
  lmStudio: z.boolean()
})
export type LocalEnhancerOwnFilesState = z.infer<typeof localEnhancerOwnFilesSchema>

/**
 * A model chosen on Hugging Face, with the same state a catalogue model has. Its id is the one its file has in
 * `own` once it is complete, where what it can do is read. `problem` is why a complete one is not offered there.
 */
export const localEnhancerHubDownloadSchema = localEnhancerModelEntryStateSchema.omit({ needsBuild: true }).extend({
  id: z.string().regex(LOCAL_ENHANCER_OWN_FILE_ID),
  repository: z.string(),
  name: z.string(),
  quantisation: z.string().nullable(),
  licence: z.string().nullable(),
  totalBytes: z.number().nonnegative(),
  parts: z.number().int().positive(),
  /** It is downloaded with a projector, which lets it see pictures. */
  projector: z.boolean(),
  problem: z.string().nullable()
})
export type LocalEnhancerHubDownload = z.infer<typeof localEnhancerHubDownloadSchema>

export const localEnhancerModelListSchema = z.object({
  entries: z.array(localEnhancerModelEntryStateSchema),
  /** What was chosen on Hugging Face, complete or not. */
  hub: z.array(localEnhancerHubDownloadSchema),
  /** The user's own files, from MAIN's last walk (never walked for a push). */
  own: localEnhancerOwnFilesSchema,
  freeBytes: z.number().nonnegative().nullable(),
  /**
   * The graphics card, to guess what fits on it: its memory (null when it could not be read), or that llama.cpp
   * runs on the processor. Left out until it was read; a push brings it then.
   */
  card: z.object({ processor: z.boolean(), bytes: z.number().nonnegative().nullable() }).optional(),
  llamaBuild: z.string(),
  deleting: z.string().nullable(),
  /** The models that wait for their download, in the queue's order. */
  waiting: z.array(z.string()),
  catalog: z.object({
    revision: z.number().int().nullable(),
  })
})
export type LocalEnhancerModelList = z.infer<typeof localEnhancerModelListSchema>

/** `localEnhancer:addOwnFolder`: whether a folder was chosen and added, and the list after. */
export const localEnhancerAddOwnFolderResultSchema = z.object({
  added: z.boolean(),
  view: localEnhancerModelListSchema
})
export type LocalEnhancerAddOwnFolderResult = z.infer<typeof localEnhancerAddOwnFolderResultSchema>

/**
 * `localEnhancer:downloadModel`, `:cancelModelDownload`, `:deleteModel`: a model id the catalogue in use lists. Only a
 * catalogue id: the app never downloads, changes or deletes a file of the user's own.
 */
export const localEnhancerModelActionSchema = z.object({ modelId: localEnhancerCatalogModelIdSchema })

/** `localEnhancer:removeOwnFolder`, `:openOwnFolder`: a folder id the own files' list gave. */
export const localEnhancerOwnFolderActionSchema = z.object({
  folderId: z.string().regex(LOCAL_ENHANCER_OWN_FOLDER_ID)
})

/** `localEnhancer:setLmStudioFiles`: LM Studio's switch. */
export const localEnhancerLmStudioSwitchSchema = z.object({ on: z.boolean() })

/** `localEnhancer:openOwnFolder`: whether Explorer opened it. */
export const localEnhancerOpenOwnFolderResultSchema = z.object({ opened: z.boolean() })

// ── The search of Hugging Face ──────────────────────

/** `localEnhancer:hubSearch`: what the user typed (a pasted link is read by MAIN) and the order. */
export const localEnhancerHubSearchSchema = z.object({ words: z.string().max(HUB_QUERY_MAX_CHARS * 5), sort: z.enum(HUB_SORTS) }).strict()

/** One repository found. Its name is third-party text, held to Hugging Face's own pattern. */
export const localEnhancerHubListingSchema = z.object({
  repository: z.string().regex(HUGGING_FACE_REPOSITORY),
  downloads: z.number().nonnegative(),
  likes: z.number().nonnegative(),
  updatedAt: z.string().nullable(),
  licence: z.string().nullable()
})
export type LocalEnhancerHubListing = z.infer<typeof localEnhancerHubListingSchema>

/** `localEnhancer:hubSearch`, `:hubMore`: a page. `words` is what was really sent; `leftOut` what no chat could use. */
export const localEnhancerHubPageSchema = z.object({
  words: z.string(),
  sort: z.enum(HUB_SORTS),
  results: z.array(localEnhancerHubListingSchema),
  leftOut: z.number().int().nonnegative(),
  more: z.boolean()
})
export type LocalEnhancerHubPage = z.infer<typeof localEnhancerHubPageSchema>

const hubChoiceId = z.string().regex(/^[0-9a-f]{16}$/)

/** `localEnhancer:hubRepository`, `:hubOpenPage`: a repository by its name, never an address. */
export const localEnhancerHubRepositoryActionSchema = z.object({ repository: z.string().regex(HUGGING_FACE_REPOSITORY) }).strict()

/** `localEnhancer:hubDownload`: a choice MAIN showed of the repository opened last. */
export const localEnhancerHubDownloadActionSchema = z
  .object({ repository: z.string().regex(HUGGING_FACE_REPOSITORY), choiceId: hubChoiceId })
  .strict()

/** `localEnhancer:hubResume`, `:hubCancel`, `:hubDelete`: a model chosen on Hugging Face, by the id its record gives it. */
export const localEnhancerHubModelActionSchema = z.object({ modelId: z.string().regex(LOCAL_ENHANCER_OWN_FILE_ID) }).strict()

export const localEnhancerHubRepositorySchema = z.object({
  listing: localEnhancerHubListingSchema,
  choices: z.array(
    z.object({
      choiceId: hubChoiceId,
      name: z.string(),
      quantisation: z.string().nullable(),
      bytes: z.number().nonnegative(),
      parts: z.number().int().positive(),
      /** A guess at how it sits on this computer's graphics card (`hubCardFit`), not the drive's room. */
      cardFit: z.enum(HUB_CARD_FITS),
      /** Whether the models' drive has room for it. */
      roomFits: z.boolean(),
      /** The catalogue's model that is this very file, by its name. */
      inList: z.string().nullable(),
      /** The id of the download that is these very files. */
      downloadId: z.string().nullable()
    })
  ),
  /** The size of the projector a model of it would most likely come with; null when it holds none. */
  projectorBytes: z.number().nonnegative().nullable(),
  leftOut: z.number().int().nonnegative(),
  unsafe: z.number().int().nonnegative(),
  /** The graphics card's memory; null when it could not be read. */
  cardBytes: z.number().nonnegative().nullable()
})
export type LocalEnhancerHubRepository = z.infer<typeof localEnhancerHubRepositorySchema>
export type LocalEnhancerHubChoice = LocalEnhancerHubRepository['choices'][number]

/** `localEnhancer:hubDownload`: queued, with the list after; or the repository changed, and what it holds now. */
export const localEnhancerHubDownloadResultSchema = z.object({
  /** The queued model's id; null when nothing was queued. */
  modelId: z.string().nullable(),
  repository: localEnhancerHubRepositorySchema,
  changed: z.boolean(),
  view: localEnhancerModelListSchema
})
export type LocalEnhancerHubDownloadResult = z.infer<typeof localEnhancerHubDownloadResultSchema>

export const localEnhancerHubOpenPageResultSchema = z.object({ opened: z.boolean() })

