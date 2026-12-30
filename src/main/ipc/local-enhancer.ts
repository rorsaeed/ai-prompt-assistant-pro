import { BrowserWindow, app, shell } from 'electron'
import { mkdir } from 'node:fs/promises'
import { dirname, join, relative } from 'node:path'
import {
  IPC,
  localEnhancerCatalogSchema,
  localEnhancerChooseStorageFolderResultSchema,
  localEnhancerOpenStorageFolderResultSchema,
  localEnhancerInstallStateSchema,
  localEnhancerLoadSchema,
  localEnhancerStatusSchema,

  localEnhancerModelActionSchema,
  localEnhancerModelListSchema,
  localEnhancerAddOwnFolderResultSchema,
  localEnhancerLmStudioSwitchSchema,
  localEnhancerOpenOwnFolderResultSchema,
  localEnhancerOwnFolderActionSchema,
  localEnhancerHubDownloadActionSchema,
  localEnhancerHubDownloadResultSchema,
  localEnhancerHubModelActionSchema,
  localEnhancerHubOpenPageResultSchema,
  localEnhancerHubPageSchema,
  localEnhancerHubRepositoryActionSchema,
  localEnhancerHubRepositorySchema,
  localEnhancerHubSearchSchema,
  type LocalEnhancerHubDownload,
  type LocalEnhancerHubPage,
  type LocalEnhancerHubRepository,
  type LocalEnhancerModelEntryState,
  type LocalEnhancerModelList,
  type LocalEnhancerOwnFilesState, } from '@shared/ipc'
import { LOCAL_ENHANCER_OWN_FILE_SENTENCES, isLocalEnhancerOwnFileId } from '@shared/local-enhancer-own-files'
import {
  effectiveLlamaCppBuild,
  storedLlamaCppBackend,
  DEFAULT_LOCAL_ENHANCER_STORAGE_MODE,
  resolveLocalEnhancerStorageRoot
} from '@shared/local-enhancer'
import { isCancel } from '../providers/errors'
import { isExistingDirectory } from '../save-folder'
import { broadcastConfig } from './config'
import { GraphicsMemory } from '../graphics-memory'

import type { IpcContext } from './context'
import { handle, stringSchema, voidSchema, windowFor } from './handle'

import { LOCAL_ENHANCER_LABEL, LOCAL_ENHANCER_PROVIDER_ID } from '@shared/config'

import { showOpenDialog } from '../dialogs'
import type { LocalEnhancerRuntime } from '../local-enhancer'

import {
  LocalEnhancerCatalogReader,
  localEnhancerBundledCatalogPath
} from '../local-enhancer-catalog'
import {
  localEnhancerModelProblem,
  localEnhancerModelsInUse,
  primeLocalEnhancerModels,
  setLocalEnhancerOwnFilesInUse
} from '../local-enhancer-models'
import { LocalEnhancerOwnFiles, type LocalEnhancerOwnFolderSettings } from '../local-enhancer-own-files'
import { LocalEnhancerModelDownloads, localEnhancerHasRoom } from '../local-enhancer-downloads'
import { hubCardFit, hubLikelyProjector, hubQueryWords } from '@shared/hugging-face-models'

import { HubDownloads } from '../hugging-face/downloads'
import { HuggingFaceHub, hubPageUrl } from '../hugging-face/hub'
import { HubSearch, type HubSearchPage, type HubShownRepository } from '../hugging-face/search'

/** One model-list download queue per runtime, and every one made, for the quit. */
const downloadQueues = new WeakMap<LocalEnhancerRuntime, LocalEnhancerModelDownloads>()
const everyQueue = new Set<LocalEnhancerModelDownloads>()

/** The model list's queue for `ctx`'s runtime, made on first use; its changes are pushed to every window. */
export function localEnhancerDownloads(ctx: Pick<IpcContext, 'localEnhancer' | 'paths'>): LocalEnhancerModelDownloads {
  let queue = downloadQueues.get(ctx.localEnhancer)
  if (queue === undefined) {
    const made = new LocalEnhancerModelDownloads({
      runtime: ctx.localEnhancer,
      onChange: (reason) => pushModelList(ctx, reason === 'settled'),
      // A model from Hugging Face that is complete now, or gone, is listed (or not) before the window hears of it.
      onFiles: async (id) => {
        if (isLocalEnhancerOwnFileId(id)) await ownFilesLists.get(ctx.localEnhancer)?.refreshDownloads()
      }
    })
    queue = made
    downloadQueues.set(ctx.localEnhancer, made)
    everyQueue.add(made)
  }
  return queue
}

/** A model download runs or waits, or a delete runs: the storage root does not move under any of them. */
export function localEnhancerModelDownloading(runtime: LocalEnhancerRuntime): boolean {
  return downloadQueues.get(runtime)?.busy ?? false
}

/** The app's sentence for a storage move asked while the model list downloads. */
export const LOCAL_ENHANCER_DOWNLOADING_REFUSAL = `Wait for the model download of ${LOCAL_ENHANCER_LABEL} to finish, or cancel it, before changing this.`

/** The quit (and a test's teardown): every queue emptied, every running download stopped (its part stays). */
export function cancelAllLocalEnhancerModelDownloads(): void {
  for (const queue of everyQueue) queue.cancelAll()
}

/** The user's own files, one list per runtime, made when the domain registers (reading nothing until asked). */
const ownFilesLists = new WeakMap<LocalEnhancerRuntime, LocalEnhancerOwnFiles>()

/** What the user chose on Hugging Face, one list of records per runtime. */
const hubLists = new WeakMap<LocalEnhancerRuntime, HubDownloads>()

/** The records of what was chosen on Hugging Face for `ctx`'s runtime, made on first use. */
export function localEnhancerHubDownloads(ctx: Pick<IpcContext, 'localEnhancer'>): HubDownloads {
  let list = hubLists.get(ctx.localEnhancer)
  if (list === undefined) {
    list = new HubDownloads({ policy: ctx.localEnhancer.isolation, modelsRoot: () => ctx.localEnhancer.modelsRoot })
    hubLists.set(ctx.localEnhancer, list)
  }
  return list
}

/** The own files' folders and LM Studio's switch, from the Local Enhancer's provider entry (machine-only fields). */
function ownFolderSettings(ctx: Pick<IpcContext, 'config'>): LocalEnhancerOwnFolderSettings {
  const provider = ctx.config.providerConfig(LOCAL_ENHANCER_PROVIDER_ID)
  return {
    folders: (provider.local_enhancer_own_folders ?? []).filter((folder) => folder.length > 0),
    lmStudio: provider.local_enhancer_lmstudio_files !== false
  }
}

/** The own files' list for `ctx`'s runtime, made on first use; a walk that ends pushes the model list to every window. */
export function localEnhancerOwnFiles(ctx: Pick<IpcContext, 'localEnhancer' | 'paths' | 'config'>): LocalEnhancerOwnFiles {
  let list = ownFilesLists.get(ctx.localEnhancer)
  if (list === undefined) {
    const paths = ctx.paths
    const made = new LocalEnhancerOwnFiles({
      policy: ctx.localEnhancer.isolation,
      storageRoot: () => ctx.localEnhancer.storageRoot,
      dataRoot: () => paths.root,
      dataFolders: () => [
        paths.dataDir,
        paths.tempImagesDir,
        paths.tempVideosDir,
        paths.mediaToolsDir
      ],
      settings: () => ownFolderSettings(ctx),
      downloads: () => {
        const hub = localEnhancerHubDownloads(ctx)
        return hub
          .list()
          .filter((item) => hub.complete(item))
          .map((item) => ({
            id: item.id,
            dir: join(ctx.localEnhancer.modelsRoot, item.folder),
            files: item.record.files.map((file) => file.name),
            name: item.record.name
          }))
      },
      onChange: () => pushModelList(ctx, false)
    })
    list = made
    ownFilesLists.set(ctx.localEnhancer, made)
  }
  return list
}

/**
 * Why the storage root may not move to `root` (null: the default root), or null. *Choose folder…* and
 * the config patch both ask before anything is written. A root that is already in use is no move, so it is never
 * refused: a folder added around it earlier stays as it is.
 */
export async function localEnhancerStorageRootProblem(
  ctx: Pick<IpcContext, 'localEnhancer' | 'paths' | 'config'>,
  root: string | null
): Promise<string | null> {
  const next = root ?? ctx.localEnhancer.defaultRoot
  if (relative(ctx.localEnhancer.storageRoot, next) === '') return null
  return localEnhancerOwnFiles(ctx).storageRootProblem(next)
}

/** The own files as the model list shows them: MAIN's last walk (no disk read), each file's use by the runtime. */
function ownFilesView(ctx: Pick<IpcContext, 'localEnhancer' | 'paths'>): LocalEnhancerOwnFilesState {
  const list = ownFilesLists.get(ctx.localEnhancer)
  if (list === undefined) return { walking: false, walkedAt: null, files: [], folders: [], lmStudio: true }
  const view = list.view()
  return {
    ...view,
    files: view.files.map((file) => ({ ...file, inUse: ctx.localEnhancer.holdsModel(file.id) })),
    folders: view.folders.map((folder) => ({ ...folder, problems: [...folder.problems] }))
  }
}

/** The models chosen on Hugging Face as the list shows them, by the states a catalogue model has. */
function hubDownloadsView(
  ctx: Pick<IpcContext, 'localEnhancer' | 'paths'>,
  freeBytes: number | null
): LocalEnhancerHubDownload[] {
  const runtime = ctx.localEnhancer
  const snapshot = localEnhancerDownloads(ctx).snapshot()
  const queued = new Map(snapshot.queue.map((item) => [item.id, item]))
  return localEnhancerHubDownloads(ctx)
    .list()
    .map(({ id, record }) => {
      const disk = runtime.modelDiskState(id)
      const item = queued.get(id)
      const onDisk = disk.files > 0 && disk.present === disk.files
      return {
        id,
        repository: record.repository,
        name: record.name,
        quantisation: record.quantisation,
        licence: record.licence,
        totalBytes: record.files.reduce((sum, file) => sum + file.size, 0),
        parts: record.files.filter((file) => file.role === 'model').length,
        projector: record.files.some((file) => file.role === 'mmproj'),
        state: item?.state ?? (onDisk ? 'downloaded' : disk.present > 0 ? 'partial' : 'missing'),
        receivedBytes: item?.receivedBytes ?? 0,
        checking: item?.checking ?? false,
        bytesOnDisk: disk.bytesOnDisk,
        missingBytes: disk.missingBytes,
        filesOnDisk: disk.present,
        files: disk.files,
        fits: localEnhancerHasRoom(disk.missingBytes, freeBytes),
        inUse: runtime.holdsModel(id),
        failure: snapshot.failures[id] ?? null,
        problem: onDisk ? (ownFilesLists.get(runtime)?.downloadProblem(id) ?? null) : null
      }
    })
}

/** The drive's free space, read on request (a view built for a progress push reuses the last reading). */
const freeSpace = new WeakMap<LocalEnhancerRuntime, number | null>()

/** The graphics card's memory, read once per runtime and only in a real launch: a test never depends on its machine. */
const graphicsCards = new WeakMap<LocalEnhancerRuntime, GraphicsMemory>()
function graphicsCard(runtime: LocalEnhancerRuntime): GraphicsMemory {
  let card = graphicsCards.get(runtime)
  if (card === undefined) {
    card = runtime.isolation.mode === 'real' ? new GraphicsMemory() : new GraphicsMemory(() => Promise.resolve(null))
    graphicsCards.set(runtime, card)
  }
  return card
}

/** The card as the list carries it, from what is known already; left out until it was read. */
function cardView(runtime: LocalEnhancerRuntime): Pick<LocalEnhancerModelList, 'card'> {
  if (runtime.llamaBackend === 'cpu') return { card: { processor: true, bytes: null } }
  const { bytes } = graphicsCard(runtime)
  return bytes === undefined ? {} : { card: { processor: false, bytes } }
}

/** The model list as it is now: every model of the catalogue in use with its state, the drive, the catalogue's read. */
export async function localEnhancerModelListView(
  ctx: Pick<IpcContext, 'localEnhancer' | 'paths'>,
  options: { readonly readSpace: boolean } = { readSpace: true }
): Promise<LocalEnhancerModelList> {
  const runtime = ctx.localEnhancer
  const queue = localEnhancerDownloads(ctx)
  if (options.readSpace || !freeSpace.has(runtime)) freeSpace.set(runtime, await runtime.modelsDriveFree())
  const freeBytes = freeSpace.get(runtime) ?? null
  const book = runtime.modelBook()
  const snapshot = queue.snapshot()
  const queued = new Map(snapshot.queue.map((item) => [item.id, item]))
  const entries: LocalEnhancerModelEntryState[] = book.ids.map((id) => {
    const disk = runtime.modelDiskState(id)
    const item = queued.get(id)
    const onDisk = disk.files > 0 && disk.present === disk.files
    return {
      id,
      state: item?.state ?? (onDisk ? 'downloaded' : disk.present > 0 ? 'partial' : 'missing'),
      receivedBytes: item?.receivedBytes ?? 0,
      checking: item?.checking ?? false,
      bytesOnDisk: disk.bytesOnDisk,
      missingBytes: disk.missingBytes,
      filesOnDisk: disk.present,
      files: disk.files,
      fits: localEnhancerHasRoom(disk.missingBytes, freeBytes),
      needsBuild: runtime.newerBuildNeeded(id),
      inUse: runtime.holdsModel(id),
      failure: snapshot.failures[id] ?? null
    }
  })
  return {
    entries,
    hub: hubDownloadsView(ctx, freeBytes),
    own: ownFilesView(ctx),
    freeBytes,
    ...cardView(runtime),
    llamaBuild: runtime.llamaBuild,
    deleting: snapshot.deleting,
    waiting: snapshot.queue.filter((item) => item.state === 'waiting').map((item) => item.id),
    catalog: { revision: book.revision }
  }
}

/** Pushes the model list to every window (`localEnhancer:modelsChanged`); pushes made meanwhile collapse into one. */
const pushing = new WeakMap<LocalEnhancerRuntime, { again: boolean; space: boolean }>()
function pushModelList(ctx: Pick<IpcContext, 'localEnhancer' | 'paths'>, readSpace: boolean): void {
  const running = pushing.get(ctx.localEnhancer)
  if (running !== undefined) {
    running.again = true
    running.space ||= readSpace
    return
  }
  const state = { again: false, space: readSpace }
  pushing.set(ctx.localEnhancer, state)
  void (async () => {
    try {
      do {
        const space = state.space
        state.again = false
        state.space = false
        try {
          const view = localEnhancerModelListSchema.parse(await localEnhancerModelListView(ctx, { readSpace: space }))
          for (const win of BrowserWindow.getAllWindows()) {
            if (!win.isDestroyed()) win.webContents.send(IPC.localEnhancerModelsChanged, view)
          }
        } catch {
          // A view that cannot be built now is built again at the next change or read.
        }
      } while (state.again)
    } finally {
      pushing.delete(ctx.localEnhancer)
    }
  })()
}

/** One catalogue reader per runtime, made when the domain registers (reading nothing until asked). */
const catalogReaders = new WeakMap<LocalEnhancerRuntime, LocalEnhancerCatalogReader>()

/**
 * Built-in AI · Text's catalogue reader: `current` is the catalogue in use (no network), `refreshIfDue` the day's
 * read of the published copy, which only the model list asks for. Its isolation is the runtime's own policy.
 */
export function localEnhancerCatalogReader(ctx: Pick<IpcContext, 'localEnhancer' | 'paths'>): LocalEnhancerCatalogReader {
  let reader = catalogReaders.get(ctx.localEnhancer)
  if (reader === undefined) {
    reader = new LocalEnhancerCatalogReader({
      bundledPath: localEnhancerBundledCatalogPath(app.getAppPath())
    })
    catalogReaders.set(ctx.localEnhancer, reader)
  }
  return reader
}

type FolderContext = Pick<IpcContext, 'localEnhancer' | 'paths' | 'config'>

/** The stored build, back end and folder reach the two runtimes (a Save, *Choose folder…*, the setup page's drive). */
function applyLocalEnhancerSettings(ctx: FolderContext): void {
  const provider = ctx.config.providerConfig(LOCAL_ENHANCER_PROVIDER_ID)
  const own = localEnhancerOwnFiles(ctx)
  ctx.localEnhancer.setLlamaCppBuild(effectiveLlamaCppBuild(provider.llama_cpp_build))
  // A backend changed here installs that build again on the next load (the marker names both).
  ctx.localEnhancer.setLlamaCppBackend(storedLlamaCppBackend(provider.llama_cpp_backend))
  const storageRoot = resolveLocalEnhancerStorageRoot(
    provider.local_enhancer_storage_mode ?? DEFAULT_LOCAL_ENHANCER_STORAGE_MODE,
    provider.local_enhancer_custom_path ?? '',
    dirname(app.getPath('exe'))
  )
  // A storage move empties the model list's queue (the move itself is refused while it holds anything).
  const rootBefore = ctx.localEnhancer.storageRoot
  ctx.localEnhancer.setStorageRoot(storageRoot)
  if (ctx.localEnhancer.storageRoot !== rootBefore) {
    downloadQueues.get(ctx.localEnhancer)?.cancelAll()
    // The app's own folder for the user's files moved with the root.
    if (own.view().walkedAt !== null) void own.refresh().catch(() => undefined)
    // The window moves it and lists the models: what fits is the new drive's. At launch no list was read yet.
    if (freeSpace.has(ctx.localEnhancer)) pushModelList(ctx, true)
  }
}

/**
 * Why Built-in AI's folder may not move now, wherever it was going, in the app's words; null when it may. *Choose
 * folder…* and the setup page's drive ask it before anything else.
 */
export function localEnhancerFolderBusy(ctx: Pick<FolderContext, 'localEnhancer'>): string | null {
  if (ctx.localEnhancer.status().state === 'preparing') {
    return 'Wait for the download to finish, or cancel it, before changing the folder.'
  }
  // Nor while the model list downloads, or a model waits its turn, or one is being deleted.
  return localEnhancerModelDownloading(ctx.localEnhancer) ? LOCAL_ENHANCER_DOWNLOADING_REFUSAL : null
}

/** Why the folder may not become `root` (null: the default), in the app's words; null when it may. */
export async function localEnhancerFolderProblem(ctx: FolderContext, root: string | null): Promise<string | null> {
  return localEnhancerStorageRootProblem(ctx, root)
}

/** Moves Built-in AI's folder, once the two above allow it: `custom` is its new place, null the app's default one. */
export function moveLocalEnhancerFolder(ctx: FolderContext, custom: string | null): void {
  broadcastConfig(
    ctx.config.mutate(() => {
      const provider = ctx.config.providerConfig(LOCAL_ENHANCER_PROVIDER_ID)
      provider.local_enhancer_storage_mode = custom === null ? 'appdata' : 'custom'
      if (custom !== null) provider.local_enhancer_custom_path = custom
    })
  )
  applyLocalEnhancerSettings(ctx)
}

/**
 * The typed surface for `LocalEnhancerRuntime`.
 *
 * The renderer binds the install dialog, the download dialog and the settings screen to
 * these channels.
 *
 * The renderer's whole vocabulary is a catalogue model id. `applySettings` is
 * how the config screen's storage-mode and build-tag fields reach the runtime:
 * the renderer writes them into `config.json` through the existing config
 * channel and then asks MAIN to re-read them, so a custom storage **path** is
 * resolved here from persisted config rather than passed across the bridge.
 */
export function registerLocalEnhancer(ctx: IpcContext): void {
  // The catalogue's reader exists from here on. MAIN's one accessor answers from the catalogue in
  // use from now on (the bundled copy at once, a published copy the cache holds as soon as it is read; no network).
  const reader = localEnhancerCatalogReader(ctx)
  primeLocalEnhancerModels(reader)
  // The user's own files, which the runtime launches and every id check reads (walked when first asked).
  const own = localEnhancerOwnFiles(ctx)
  ctx.localEnhancer.setOwnFiles(own)
  // And what the user chose on Hugging Face, by its records.
  const hubDownloads = localEnhancerHubDownloads(ctx)
  ctx.localEnhancer.setHubDownloads(hubDownloads)
  setLocalEnhancerOwnFilesInUse(own)

  // The catalogue in use, read again (never from the network), its models in order.
  handle(IPC.localEnhancerCatalog, voidSchema, localEnhancerCatalogSchema, async () =>
    (await localEnhancerModelsInUse(reader)).models.map((model) => ({ ...model, reasoningEfforts: [...model.reasoningEfforts] }))
  )

  handle(IPC.localEnhancerStatus, voidSchema, localEnhancerStatusSchema, () =>
    ctx.localEnhancer.status()
  )

  handle(IPC.localEnhancerInstallState, voidSchema, localEnhancerInstallStateSchema, async () => {
    // Every model of the catalogue in use, the seven among them.
    const book = await localEnhancerModelsInUse(reader)
    // And every own file MAIN lists: it is on this computer, never downloaded. As the last
    // walk left them. A message to any model asks this first, and a folder on a drive that does not answer must not
    // hold it; a walk that has not run yet is started, and pushes the model list when it ends.
    void own.current().catch(() => undefined)
    return {
      llamaCppInstalled: ctx.localEnhancer.isLlamaCppInstalled(),
      llamaBuild: ctx.localEnhancer.llamaBuild,
      llamaBackend: ctx.localEnhancer.llamaBackend,
      detectedBackend: ctx.localEnhancer.detectedBackend,
      storageRoot: ctx.localEnhancer.storageRoot,
      downloadedModelIds: [
        ...book.ids.filter((id) => ctx.localEnhancer.isModelDownloaded(id)),
        ...own.view().files.map((file) => file.id)
      ]
    }
  })

  handle(
    IPC.localEnhancerInstallRuntime,
    voidSchema,
    localEnhancerStatusSchema,
    async () => {
      const { localEnhancer } = ctx
      if (localEnhancer.preparing && !localEnhancer.isLlamaCppInstalled()) {
        // The setup page may be installing it: a healthy download is waited for, not refused. When somebody
        // cancels that one, no second one starts by itself; when it failed, this press tries again.
        await localEnhancer.whenIdle()
        if (localEnhancer.isLlamaCppInstalled() || localEnhancer.status().state !== 'error') return localEnhancer.status()
      }
      try {
        await localEnhancer.ensureLlamaCppRuntime()
      } catch (error) {
        // Cancellation is a settled state, not a failure: the runtime has
        // already cleaned up and reported `idle`.
        if (!isCancel(error)) throw error
      }
      return localEnhancer.status()
    }
  )

  handle(
    IPC.localEnhancerLoad,
    localEnhancerLoadSchema,
    localEnhancerStatusSchema,
    async ({ modelId }) => {
      // An id the catalogue in use does not list is refused here, before anything is stopped, downloaded
      // or started (the schema has already refused anything that is no id at all). An own id is held to
      // the own files' list by its load, before anything is stopped, so that Cancel reaches the walk it may wait for.
      if (!isLocalEnhancerOwnFileId(modelId)) {
        const problem = localEnhancerModelProblem(modelId, await localEnhancerModelsInUse(reader))
        if (problem !== null) throw new Error(problem)
      }
      try {
        await ctx.localEnhancer.loadModel(modelId)
      } catch (error) {
        if (!isCancel(error)) throw error
      }
      return ctx.localEnhancer.status()
    }
  )

  handle(IPC.localEnhancerUnload, voidSchema, localEnhancerStatusSchema, async () => {
    await ctx.localEnhancer.unloadModel()
    return ctx.localEnhancer.status()
  })

  handle(IPC.localEnhancerCancel, voidSchema, voidSchema, () => ctx.localEnhancer.cancel())

  handle(IPC.localEnhancerLatestBuild, voidSchema, stringSchema, () =>
    ctx.localEnhancer.fetchLatestLlamaBuild()
  )

  handle(IPC.localEnhancerApplySettings, voidSchema, localEnhancerStatusSchema, () => {
    applyLocalEnhancerSettings(ctx)
    return ctx.localEnhancer.status()
  })

  /**
   * "Choose folder…" beside the storage location. The folder comes from MAIN's own
   * dialog and is written to `config.json` as a custom root, exactly what typing it into the
   * custom path field would store; the renderer never names it. Refused while a download or
   * an install is in flight, so the root never moves under one.
   */
  handle(
    IPC.localEnhancerChooseStorageFolder,
    voidSchema,
    localEnhancerChooseStorageFolderResultSchema,
    async (_input, event) => {
      const busy = localEnhancerFolderBusy(ctx)
      if (busy !== null) throw new Error(busy)
      const window = windowFor(event)
      const current = ctx.localEnhancer.storageRoot
      const options: Electron.OpenDialogOptions = {
        title: 'Choose where Built-in AI stores its models',
        buttonLabel: 'Choose folder',
        properties: ['openDirectory', 'createDirectory'],
        ...(isExistingDirectory(current) ? { defaultPath: current } : {})
      }
      const picked = await showOpenDialog(window, options)
      const folder = picked.filePaths[0]
      if (picked.canceled || folder === undefined) {
        return { changed: false, status: ctx.localEnhancer.status() }
      }
      const problem = await localEnhancerFolderProblem(ctx, folder)
      if (problem !== null) throw new Error(problem)
      moveLocalEnhancerFolder(ctx, folder)
      return { changed: true, status: ctx.localEnhancer.status() }
    }
  )

  /**
   * "Open folder" opens the root MAIN resolved, created first so a root that holds
   * nothing yet still opens. Under `APA_APP_DATA_ROOT` the injected opener records it instead.
   */
  const openFolder = ctx.openFolder ?? ((path: string): Promise<string> => shell.openPath(path))
  handle(
    IPC.localEnhancerOpenStorageFolder,
    voidSchema,
    localEnhancerOpenStorageFolderResultSchema,
    async () => {
      const root = ctx.localEnhancer.storageRoot
      try {
        await mkdir(root, { recursive: true })
      } catch {
        return { opened: false }
      }
      const error = await openFolder(root)
      return { opened: error.length === 0 }
    }
  )

  // ── The model list ────────────────────────

  const queue = localEnhancerDownloads(ctx)

  /** The view, with the catalogue in use read again first (never from the network). */
  const view = async (): Promise<LocalEnhancerModelList> => {
    await localEnhancerModelsInUse(reader)
    // The first time the list is asked for, the own files are walked behind it (the view says so, and
    // the list is pushed again when the walk ends). A push never walks.
    if (own.view().walkedAt === null && !own.view().walking) void own.refresh().catch(() => undefined)
    // The card is read behind it in the same way, once.
    void graphicsCard(ctx.localEnhancer).load(() => pushModelList(ctx, false))
    return localEnhancerModelListView(ctx, { readSpace: true })
  }

  /** A model id the catalogue in use lists, or the app's sentence. */
  const listed = async (modelId: string): Promise<void> => {
    const problem = localEnhancerModelProblem(modelId, await localEnhancerModelsInUse(reader))
    if (problem !== null) throw new Error(problem)
  }

  handle(IPC.localEnhancerModelList, voidSchema, localEnhancerModelListSchema, () => view())

  /** Queued behind the one that runs; answers at once, with the model waiting or downloading. */
  handle(IPC.localEnhancerDownloadModel, localEnhancerModelActionSchema, localEnhancerModelListSchema, async ({ modelId }) => {
    await listed(modelId)
    queue.download(modelId)
    return view()
  })

  handle(
    IPC.localEnhancerCancelModelDownload,
    localEnhancerModelActionSchema,
    localEnhancerModelListSchema,
    async ({ modelId }) => {
      await listed(modelId)
      queue.cancel(modelId)
      return view()
    }
  )

  /** Only that model's own files; refused while it is loaded, in use, downloading or waiting. */
  handle(IPC.localEnhancerDeleteModel, localEnhancerModelActionSchema, localEnhancerModelListSchema, async ({ modelId }) => {
    await listed(modelId)
    await queue.delete(modelId)
    return view()
  })

  // ── The user's own files ──────────────────

  /** Every folder walked again (a header read again only when its file changed); answers when the walk ends. */
  handle(IPC.localEnhancerRefreshOwnFiles, voidSchema, localEnhancerModelListSchema, async () => {
    hubDownloads.reload()
    await own.refresh()
    return view()
  })

  /**
   * *Add folder*: a folder chosen in MAIN's own dialog, refused in the app's words when it is the app's data or model
   * folder, already listed or inside one, or outside the test's own folder under a test hook. Stored as a machine-only
   * provider field (never exported), then walked.
   */
  handle(IPC.localEnhancerAddOwnFolder, voidSchema, localEnhancerAddOwnFolderResultSchema, async (_input, event) => {
    const picked = await showOpenDialog(windowFor(event), {
      title: `Choose a folder of GGUF files for ${LOCAL_ENHANCER_LABEL}`,
      buttonLabel: 'Add folder',
      properties: ['openDirectory']
    })
    const folder = picked.filePaths[0]
    if (picked.canceled || folder === undefined) return { added: false, view: await view() }
    const problem = await own.addFolderProblem(folder)
    if (problem !== null) throw new Error(problem)
    broadcastConfig(
      ctx.config.mutate(() => {
        const provider = ctx.config.providerConfig(LOCAL_ENHANCER_PROVIDER_ID)
        provider.local_enhancer_own_folders = [...(provider.local_enhancer_own_folders ?? []), folder]
      })
    )
    await own.refresh()
    return { added: true, view: await view() }
  })

  /** *Remove*: the folder leaves the list; nothing in it is touched. Only a folder the user added. */
  handle(IPC.localEnhancerRemoveOwnFolder, localEnhancerOwnFolderActionSchema, localEnhancerModelListSchema, async ({ folderId }) => {
    const folder = own.addedFolderOf(folderId)
    if (folder === null) {
      throw new Error(
        own.folderKindOf(folderId) === null ? LOCAL_ENHANCER_OWN_FILE_SENTENCES.unknownFolder : LOCAL_ENHANCER_OWN_FILE_SENTENCES.cannotRemove
      )
    }
    broadcastConfig(
      ctx.config.mutate(() => {
        const provider = ctx.config.providerConfig(LOCAL_ENHANCER_PROVIDER_ID)
        provider.local_enhancer_own_folders = (provider.local_enhancer_own_folders ?? []).filter((path) => path !== folder)
      })
    )
    await own.refresh()
    return view()
  })

  /** *Open*: the app's own folder (made first), an added folder or LM Studio's, in Explorer (recorded under a test root). */
  handle(IPC.localEnhancerOpenOwnFolder, localEnhancerOwnFolderActionSchema, localEnhancerOpenOwnFolderResultSchema, async ({ folderId }) => {
    const folder = await own.folderToOpen(folderId)
    if (folder === null) return { opened: false }
    const error = await openFolder(folder)
    return { opened: error.length === 0 }
  })

  /** LM Studio's switch: whether its model folder is read. Stored as a machine-only provider field, then walked. */
  handle(IPC.localEnhancerSetLmStudioFiles, localEnhancerLmStudioSwitchSchema, localEnhancerModelListSchema, async ({ on }) => {
    broadcastConfig(
      ctx.config.mutate(() => {
        ctx.config.providerConfig(LOCAL_ENHANCER_PROVIDER_ID).local_enhancer_lmstudio_files = on
      })
    )
    await own.refresh()
    return view()
  })

  // ── The search of Hugging Face ──────────────────

  const hub = new HubSearch(new HuggingFaceHub({ policy: ctx.localEnhancer.isolation }), hubDownloads)
  hubSearches.add(hub)

  const pageView = (page: HubSearchPage): LocalEnhancerHubPage => ({ ...page, results: [...page.results] })

  /** A repository as the window sees it: names, sizes and guesses, never a path, a commit or a hash. */
  const repositoryView = async (shown: HubShownRepository): Promise<LocalEnhancerHubRepository> => {
    const [memory, free, book] = await Promise.all([
      graphicsCard(ctx.localEnhancer).load(),
      ctx.localEnhancer.modelsDriveFree(),
      localEnhancerModelsInUse(reader)
    ])
    // The room was just read: the list's own reading follows it, which the window judges by from here on.
    if (freeSpace.get(ctx.localEnhancer) !== free) {
      freeSpace.set(ctx.localEnhancer, free)
      pushModelList(ctx, false)
    }
    const processor = ctx.localEnhancer.llamaBackend === 'cpu'
    const projector = hubLikelyProjector(shown.projectors)
    const listed = new Map(
      book.ids.flatMap((id) => {
        const entry = book.entry(id)
        const model = entry?.files.find((file) => file.role === 'model')
        return entry === null || model === undefined ? [] : [[model.sha256, entry.name] as const]
      })
    )
    return {
      listing: shown.listing,
      choices: shown.choices.map((choice) => {
        const bytes = choice.bytes + (projector?.size ?? 0)
        return {
          choiceId: choice.choiceId,
          name: choice.name,
          quantisation: choice.quantisation,
          bytes: choice.bytes,
          parts: choice.files.length,
          cardFit: hubCardFit(bytes, { processor, bytes: memory }),
          roomFits: localEnhancerHasRoom(bytes, free),
          inList: listed.get(choice.files[0]?.sha256 ?? '') ?? null,
          downloadId: hub.sameAs(choice)?.id ?? null
        }
      }),
      projectorBytes: projector?.size ?? null,
      leftOut: shown.leftOut,
      unsafe: shown.unsafe,
      cardBytes: processor ? null : memory
    }
  }

  /** Sent only when the user searches: the words, in one line, or the repository a pasted link names. */
  handle(IPC.localEnhancerHubSearch, localEnhancerHubSearchSchema, localEnhancerHubPageSchema, async ({ words, sort }) => {
    const sent = hubQueryWords(words)
    if (sent === null) return { words: '', sort, results: [], leftOut: 0, more: false }
    return pageView(await hub.search(sent, sort))
  })

  handle(IPC.localEnhancerHubMore, voidSchema, localEnhancerHubPageSchema, async () => pageView(await hub.more()))

  handle(IPC.localEnhancerHubRepository, localEnhancerHubRepositoryActionSchema, localEnhancerHubRepositorySchema, async ({ repository }) =>
    repositoryView(await hub.open(repository))
  )

  /**
   * A choice, from MAIN's own answer: read again, its header checked, pinned and written down, then queued as every
   * download is. Nothing is loaded when it ends.
   */
  handle(
    IPC.localEnhancerHubDownload,
    localEnhancerHubDownloadActionSchema,
    localEnhancerHubDownloadResultSchema,
    async ({ repository, choiceId }) => {
      const chosen = await hub.choose(repository, choiceId)
      if (chosen.kind === 'changed') {
        return { modelId: null, changed: true, repository: await repositoryView(chosen.repository), view: await view() }
      }
      const { id } = chosen.download
      if (!queue.holds(id) && !hubDownloads.complete(chosen.download)) queue.download(id)
      const shown = hub.shown()
      if (shown === null) throw new Error(LOCAL_ENHANCER_OWN_FILE_SENTENCES.gone)
      return { modelId: id, changed: false, repository: await repositoryView(shown), view: await view() }
    }
  )

  handle(IPC.localEnhancerHubStop, voidSchema, voidSchema, () => hub.stop())

  /** Only a model a record names: a file of the user's own has the same kind of id and is in no record. */
  const chosenOne = (modelId: string): void => {
    if (hubDownloads.get(modelId) === null) throw new Error(LOCAL_ENHANCER_OWN_FILE_SENTENCES.notTheApps)
  }

  handle(IPC.localEnhancerHubResume, localEnhancerHubModelActionSchema, localEnhancerModelListSchema, async ({ modelId }) => {
    chosenOne(modelId)
    queue.download(modelId)
    return view()
  })

  handle(IPC.localEnhancerHubCancel, localEnhancerHubModelActionSchema, localEnhancerModelListSchema, async ({ modelId }) => {
    chosenOne(modelId)
    queue.cancel(modelId)
    return view()
  })

  handle(IPC.localEnhancerHubDelete, localEnhancerHubModelActionSchema, localEnhancerModelListSchema, async ({ modelId }) => {
    chosenOne(modelId)
    await queue.delete(modelId)
    return view()
  })

  /** The repository's page in the browser, at an address built here; a test launch opens none. */
  handle(
    IPC.localEnhancerHubOpenPage,
    localEnhancerHubRepositoryActionSchema,
    localEnhancerHubOpenPageResultSchema,
    async ({ repository }) => {
      const open =
        ctx.openPage ?? (ctx.localEnhancer.isolation.mode === 'real' ? (url: string): Promise<void> => shell.openExternal(url) : null)
      if (open === null) return { opened: false }
      await open(hubPageUrl(repository))
      return { opened: true }
    }
  )
}

/** Every search made, so a quit stops what it still reads. */
const hubSearches = new Set<HubSearch>()
export function stopAllLocalEnhancerHubReads(): void {
  for (const search of hubSearches) search.stop()
}
