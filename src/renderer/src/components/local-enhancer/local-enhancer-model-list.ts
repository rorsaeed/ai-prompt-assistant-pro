import type { LocalEnhancerHubDownload, LocalEnhancerModelEntryState, LocalEnhancerModelList, LocalEnhancerStatusPayload } from '@shared/ipc'
import type { LocalEnhancerCatalogModel } from '@shared/local-enhancer-models'
import { formatStorageBytes } from '@shared/storage-bytes'
import type { BadgeTone } from '../ui/feedback'
import type { SelectOption } from '../ui/select-model'
import { LOCAL_ENHANCER_OWN_FILE_SENTENCES, isLocalEnhancerOwnFileId } from '@shared/local-enhancer-own-files'
import { LOCAL_ENHANCER_HUB_GROUP_LABEL, LOCAL_ENHANCER_OWN_GROUP_LABEL } from './local-enhancer-own-file-list'

/**
 * Built-in AI · Text's model list, as pure rules: the groups every place that chooses one of its models
 * shows (the list, the settings dialog's model choice), each model's capabilities, size and memory, and the words for
 * its state. A model's name and description are the catalogue's, plain text.
 *
 * The groups, in order: the catalogue's current models, then those it marks `older` (*Older models*: the approved
 * list marks the one of the seven it supersedes, and a newer catalogue may retire another). It adds the
 * user's own files (*Your files*) after them, under `own`.
 */

export const LOCAL_ENHANCER_MODEL_GROUPS = ['current', 'older'] as const
export type LocalEnhancerModelGroupId = (typeof LOCAL_ENHANCER_MODEL_GROUPS)[number]

export const LOCAL_ENHANCER_MODEL_GROUP_LABELS: Record<LocalEnhancerModelGroupId, string> = {
  current: 'Newer models',
  older: 'Older models'
}

export interface LocalEnhancerModelGroup {
  readonly id: LocalEnhancerModelGroupId
  readonly label: string
  readonly models: readonly LocalEnhancerCatalogModel[]
}

/** Which group a model of the catalogue is shown in: its own `status` mark decides. */
export function localEnhancerModelGroupOf(model: LocalEnhancerCatalogModel): LocalEnhancerModelGroupId {
  return model.status === 'older' ? 'older' : 'current'
}

/** The catalogue's models in their groups, each in the catalogue's own order; a group with none is left out. */
export function localEnhancerModelGroups(catalog: readonly LocalEnhancerCatalogModel[]): LocalEnhancerModelGroup[] {
  return LOCAL_ENHANCER_MODEL_GROUPS.map((id) => ({
    id,
    label: LOCAL_ENHANCER_MODEL_GROUP_LABELS[id],
    models: catalog.filter((model) => localEnhancerModelGroupOf(model) === id)
  })).filter((group) => group.models.length > 0)
}

/** What a model can do, as the list names it: pictures, video frames, thinking (audio is not sent on this path). */
export function localEnhancerCapabilityLabels(model: LocalEnhancerCatalogModel): string[] {
  const labels: string[] = []
  if (model.supportsImage) labels.push('Images')
  if (model.supportsVideo) labels.push('Video frames')
  if (model.supportsThinking || model.supportsThinkingToggle) {
    labels.push(model.supportsThinkingToggle ? 'Thinking' : 'Always thinks')
  }
  return labels
}

/** The approximate graphics memory it was measured to take, or that it was not measured. */
export function localEnhancerMemoryLine(model: LocalEnhancerCatalogModel): string {
  if (model.memoryGb === null) return 'Memory use not measured yet'
  return `About ${model.memoryGb.toLocaleString('en-US', { maximumFractionDigits: 1 })} GB of memory`
}

/** The download size, as every place shows it. */
export function localEnhancerDownloadSize(model: Pick<LocalEnhancerCatalogModel, 'totalBytes'>): string {
  return formatStorageBytes(model.totalBytes)
}

/** The pickers' two groups: what runs now, and what a first message would download. */
export const LOCAL_ENHANCER_HERE_LABEL = 'On this computer'
export const LOCAL_ENHANCER_AWAY_LABEL = 'To download'

/**
 * Where a model stands, as a picker marks it: `loaded` in memory now, `here`, `blocked` (here, and the engine
 * is too old for it), then what is under way or went wrong, and `away`.
 */
export type LocalModelStateKind = 'loaded' | 'here' | 'blocked' | 'downloading' | 'waiting' | 'partial' | 'failed' | 'away' | 'unavailable'

export interface LocalModelState {
  readonly kind: LocalModelStateKind
  /** The words beside the glyph. */
  readonly text: string
  /** What a screen reader hears after them, where the words alone would not say it. */
  readonly more: string | null
}

/** What the app knows of the files on this computer: the model list's view, and until it is read, the install state. */
export interface LocalModelKnowledge {
  readonly view: LocalEnhancerModelList | null
  readonly downloadedIds: readonly string[] | null
  /** Whether llama.cpp is installed in the build to be used; null until it was read. */
  readonly engineInstalled: boolean | null
  readonly status: Pick<LocalEnhancerStatusPayload, 'state' | 'loadedModelId'>
}

const LOADED: LocalModelState = { kind: 'loaded', text: 'Loaded', more: 'on this computer, in memory now' }

/** A model whose files are here: ready, or waiting for the engine, which nothing here runs without. */
function hereState(engineInstalled: boolean | null): LocalModelState {
  return engineInstalled === false
    ? { kind: 'blocked', text: 'Needs the engine', more: 'on this computer, and its engine is not installed' }
    : { kind: 'here', text: 'Ready', more: 'on this computer' }
}

/**
 * One of the user's own files that MAIN no longer lists, once the folders were read: a list fetched before it was
 * deleted still holds it.
 */
function ownFileLeft(id: string, view: LocalEnhancerModelList | null): boolean {
  return isLocalEnhancerOwnFileId(id) && view !== null && view.own.walkedAt !== null && !view.own.files.some((file) => file.id === id)
}

/**
 * A model's mark in a picker, or null while nothing says whether its files are here: a mark is never a guess. A row
 * the app does not know (an id of neither sort) has none either.
 */
export function localModelState(
  id: string,
  catalog: readonly LocalEnhancerCatalogModel[],
  { view, downloadedIds, engineInstalled, status }: LocalModelKnowledge
): LocalModelState | null {
  if (status.state === 'running' && status.loadedModelId === id) return LOADED
  const here = hereState(engineInstalled)
  // MAIN lists an own file only while all of it is here.
  if (isLocalEnhancerOwnFileId(id)) return ownFileLeft(id, view) ? null : here
  const model = catalog.find((candidate) => candidate.id === id)
  if (model === undefined) return null
  const entry = view?.entries.find((candidate) => candidate.id === id)
  if (entry === undefined) {
    if (downloadedIds === null) return null
    return downloadedIds.includes(id) ? here : awayState(model)
  }
  // In use and not loaded, with files still missing: a first message's load is fetching them, outside the list's queue.
  if (entry.inUse && (entry.state === 'missing' || entry.state === 'partial')) return { kind: 'downloading', text: 'Loading', more: null }
  if (entry.state === 'downloaded' && entry.needsBuild !== null) return { kind: 'blocked', text: 'Needs a newer engine', more: 'on this computer' }
  return filesState(entry, model, here)
}

/** The same for a model chosen on Hugging Face, which has a row in the model list before all of it is here. */
export function localHubModelState(download: LocalEnhancerHubDownload, { engineInstalled, status }: LocalModelKnowledge): LocalModelState {
  if (status.state === 'running' && status.loadedModelId === download.id) return LOADED
  // It arrived, and it is no model to run: here, and only to be deleted.
  if (download.problem !== null) return { kind: 'blocked', text: 'Cannot be used', more: 'on this computer' }
  return filesState(download, { totalBytes: download.totalBytes, downloadable: true }, hereState(engineInstalled))
}

const FAILED: LocalModelState = { kind: 'failed', text: 'Download failed', more: null }

/** Where a model's files stand: here, on their way, stopped halfway, or not here. */
function filesState(
  files: Pick<LocalEnhancerModelEntryState, 'state' | 'receivedBytes' | 'bytesOnDisk' | 'checking' | 'failure'>,
  model: Pick<LocalEnhancerCatalogModel, 'totalBytes' | 'downloadable'>,
  here: LocalModelState
): LocalModelState {
  switch (files.state) {
    case 'downloaded':
      return here
    case 'downloading': {
      if (files.checking) return { kind: 'downloading', text: 'Checking', more: 'its download' }
      return { kind: 'downloading', text: `${downloadShare(arrivedBytes(files), model.totalBytes)}%`, more: 'downloaded so far' }
    }
    case 'waiting':
      return { kind: 'waiting', text: 'Waiting', more: 'to download' }
    case 'partial':
      // Its small files come first: a download that failed at the large one leaves a model with files here.
      if (files.failure !== null) return FAILED
      return { kind: 'partial', text: 'A file is missing', more: null }
    case 'missing':
      if (files.failure !== null) return FAILED
      // What a cancelled download left is kept, and Resume goes on from it.
      return files.bytesOnDisk > 0 && model.downloadable && model.totalBytes > 0
        ? { kind: 'partial', text: `Stopped at ${downloadShare(files.bytesOnDisk, model.totalBytes)}%`, more: 'of its download' }
        : awayState(model)
  }
}

/** What of a model is here while it downloads: a resumed one reports 0 until its server answers, its part on the disk. */
function arrivedBytes(download: { readonly receivedBytes: number; readonly bytesOnDisk: number }): number {
  return Math.max(download.receivedBytes, download.bytesOnDisk)
}

/** A download's whole percent: never 100 before it is done, nor 0 once something arrived. */
function downloadShare(bytes: number, total: number): number {
  if (bytes <= 0 || total <= 0) return 0
  return Math.min(99, Math.max(1, Math.floor((bytes / total) * 100)))
}

function awayState(model: Pick<LocalEnhancerCatalogModel, 'totalBytes' | 'downloadable'>): LocalModelState {
  return model.downloadable
    ? { kind: 'away', text: localEnhancerDownloadSize(model), more: 'to download, not on this computer' }
    : { kind: 'unavailable', text: 'Not offered any more', more: 'not on this computer' }
}

/** The files are here, whatever keeps the model from running. */
export const LOCAL_MODEL_HERE_KINDS: ReadonlySet<LocalModelStateKind> = new Set<LocalModelStateKind>(['loaded', 'here', 'blocked'])
/** What is under way, or stopped halfway, is never folded away. */
export const LOCAL_MODEL_UNDER_WAY_KINDS: ReadonlySet<LocalModelStateKind> = new Set<LocalModelStateKind>(['downloading', 'waiting', 'partial', 'failed'])

export interface LocalModelRow<T> {
  readonly row: T
  readonly state: LocalModelState | null
}

export interface LocalModelRuns<T> {
  /** Every model whose files are here, in the order given. */
  readonly here: readonly LocalModelRow<T>[]
  /** All the others, in the order given but for the older ones, which come last. */
  readonly others: readonly LocalModelRow<T>[]
  /** Of the others, those always shown: the chosen ones, and what is downloading or stopped halfway. */
  readonly shown: readonly LocalModelRow<T>[]
  /** The rest of the others, folded into one line. */
  readonly folded: readonly LocalModelRow<T>[]
  /** Everything was looked at, the user's folders too: only then can a picker say that no model is here. */
  readonly allRead: boolean
}

/** The user's own files after those from Hugging Face, as in the model list; every other row where it was. */
function ownFilesLast<T extends { readonly id: string }>(rows: readonly T[], view: LocalEnhancerModelList | null): T[] {
  const own = new Set(view?.own.files.filter((file) => file.folderKind !== 'downloaded').map((file) => file.id))
  return [...rows.filter((row) => !own.has(row.id)), ...rows.filter((row) => own.has(row.id))]
}

/** A model on its way from Hugging Face, which no list offers before all of it is here. */
export interface LocalModelArriving {
  readonly id: string
  readonly name: string
  readonly line: string
}

export function localModelsArriving(view: LocalEnhancerModelList | null): LocalModelArriving[] {
  return (view?.hub ?? []).flatMap((download) => {
    if (download.state === 'waiting') return [{ id: download.id, name: download.name, line: 'waiting to download' }]
    if (download.state !== 'downloading') return []
    return [{ id: download.id, name: download.name, line: download.checking ? 'checking its download' : `${downloadShare(arrivedBytes(download), download.totalBytes)}% downloaded` }]
  })
}

/** The older models after the others, each in the order given. */
function olderLast<T>(items: readonly T[], idOf: (item: T) => string, catalog: readonly LocalEnhancerCatalogModel[]): T[] {
  const older = new Set(catalog.filter((model) => localEnhancerModelGroupOf(model) === 'older').map((model) => model.id))
  return [...items.filter((item) => !older.has(idOf(item))), ...items.filter((item) => older.has(idOf(item)))]
}

/**
 * A picker's rows in its two groups, or null while nothing says what is here (the caller then draws them as
 * one plain list). what is here comes first, and the rest is folded, never hidden. An own file MAIN
 * no longer lists is left out: the rows were fetched before it went, and are fetched again (`useGoneOwnFiles`).
 */
export function localModelRuns<T extends { readonly id: string }>(
  rows: readonly T[],
  catalog: readonly LocalEnhancerCatalogModel[],
  known: LocalModelKnowledge,
  chosen: readonly string[],
  /** The place's own order of the rows (the panel's: the chosen ones first). */
  arrange: (rows: readonly T[]) => readonly T[] = (given) => given
): LocalModelRuns<T> | null {
  if (known.view === null && known.downloadedIds === null) return null
  const marked = arrange(ownFilesLast(rows, known.view))
    .filter((row) => !ownFileLeft(row.id, known.view))
    .map((row) => ({ row, state: localModelState(row.id, catalog, known) }))
  const here = marked.filter(({ state }) => state !== null && LOCAL_MODEL_HERE_KINDS.has(state.kind))
  const others = olderLast(marked.filter((item) => !here.includes(item)), ({ row }) => row.id, catalog)
  const stays = ({ row, state }: LocalModelRow<T>): boolean => chosen.includes(row.id) || (state !== null && LOCAL_MODEL_UNDER_WAY_KINDS.has(state.kind))
  return {
    here,
    others,
    shown: others.filter(stays),
    folded: others.filter((item) => !stays(item)),
    allRead: known.view !== null && known.view.own.walkedAt !== null
  }
}

/** Whether a list of models that are not here can all be downloaded; a newer catalogue may have retired one. */
function allOffered(items: readonly LocalModelRow<unknown>[]): boolean {
  return items.every(({ state }) => state?.kind !== 'unavailable')
}

/** The heading over models that are not here. */
export function localModelAwayLabel(items: readonly LocalModelRow<unknown>[]): string {
  return allOffered(items) ? LOCAL_ENHANCER_AWAY_LABEL : 'Not on this computer'
}

/** The fold's line. */
export function localModelFoldLabel(folded: readonly LocalModelRow<unknown>[]): string {
  return `${folded.length} more ${allOffered(folded) ? 'to download' : 'not on this computer'}`
}

/**
 * The options of a kit Select that chooses a model, in the pickers' two groups: what is here, then what is
 * not, with its size and that the first message downloads it first (the download dialog asks). Until the
 * downloaded ids are known, the catalogue's own groups, with nothing said of what is here.
 */
export function localEnhancerModelOptions(
  catalog: readonly LocalEnhancerCatalogModel[],
  downloadedIds: readonly string[] | null,
  own: readonly LocalEnhancerCatalogModel[] = [],
  chosenId: string | null = null,
  /** Whether the user's folders were read: until then a chosen file missing from `own` is not known to be gone. */
  ownRead = true
): SelectOption[] {
  const group = (label: string): string => (downloadedIds === null ? label : LOCAL_ENHANCER_HERE_LABEL)
  // The user's own files after the catalogue's; a chosen one MAIN no longer lists stays in view, said to
  // be gone, and cannot be chosen again. Those chosen on Hugging Face before them.
  const hubOptions = own
    .filter((model) => model.fromHub === true)
    .map((model): SelectOption => ({
      value: model.id,
      label: model.label,
      group: group(LOCAL_ENHANCER_HUB_GROUP_LABEL),
      hint: LOCAL_ENHANCER_HUB_GROUP_LABEL,
      badge: localEnhancerDownloadSize(model)
    }))
  const ownOptions: SelectOption[] = own
    .filter((model) => model.fromHub !== true)
    .map((model) => ({
      value: model.id,
      label: model.label,
      group: group(LOCAL_ENHANCER_OWN_GROUP_LABEL),
      hint: 'Your own file, used where it is'
    }))
  const gone: SelectOption[] = []
  if (chosenId !== null && isLocalEnhancerOwnFileId(chosenId) && !own.some((model) => model.id === chosenId)) {
    gone.push({
      value: chosenId,
      label: ownRead ? 'A model that is gone' : 'A model file',
      group: LOCAL_ENHANCER_OWN_GROUP_LABEL,
      disabled: true,
      disabledReason: ownRead ? LOCAL_ENHANCER_OWN_FILE_SENTENCES.gone : 'Your folders have not been read yet.'
    })
  }
  if (downloadedIds === null) {
    const listed = localEnhancerModelGroups(catalog).flatMap((run) =>
      run.models.map((model): SelectOption => ({ value: model.id, label: model.label, group: run.label }))
    )
    return [...listed, ...hubOptions, ...ownOptions, ...gone]
  }
  const here = catalog.filter((model) => downloadedIds.includes(model.id))
  const away = olderLast(catalog.filter((model) => !downloadedIds.includes(model.id)), (model) => model.id, catalog)
  return [
    ...here.map((model): SelectOption => ({ value: model.id, label: model.label, group: LOCAL_ENHANCER_HERE_LABEL })),
    ...hubOptions,
    ...ownOptions,
    ...away.map((model): SelectOption => ({
      value: model.id,
      label: model.label,
      group: LOCAL_ENHANCER_AWAY_LABEL,
      badge: localEnhancerDownloadSize(model),
      hint: model.downloadable ? 'It downloads before the first message' : 'It can no longer be downloaded'
    })),
    ...gone
  ]
}

export interface LocalEnhancerEntryStatus {
  readonly label: string
  readonly tone: BadgeTone
  /** One line under the model saying where it stands; null when the badge says it all. */
  readonly line: string | null
}

/** What a waiting model's line says: its place in MAIN's queue, behind the one downloading. */
function waitingLine(view: LocalEnhancerModelList, id: string): string {
  const place = view.waiting.indexOf(id) + 1
  return place <= 1 ? 'Waiting for the download before it to finish.' : `Waiting its turn: ${place} in the queue.`
}

/**
 * A model's state in words: the badge and its line. In order: deleting, downloading (checking), waiting, in use, its
 * last download failed, downloaded, a file missing, needs a newer engine, can no longer be downloaded, no room, its
 * download not finished, not downloaded.
 */
export function localEnhancerEntryStatus(
  model: Pick<LocalEnhancerCatalogModel, 'totalBytes' | 'downloadable'>,
  entry: LocalEnhancerModelEntryState,
  view: LocalEnhancerModelList
): LocalEnhancerEntryStatus {
  const engine = entry.needsBuild === null ? null : `Needs llama.cpp ${entry.needsBuild} or newer; this computer has ${view.llamaBuild}.`
  const arrived = formatStorageBytes(Math.min(entry.bytesOnDisk, model.totalBytes))
  if (view.deleting === entry.id) return { label: 'Deleting', tone: 'info', line: 'Deleting its files…' }
  if (entry.state === 'downloading') {
    return {
      label: entry.checking ? 'Checking' : 'Downloading',
      tone: 'info',
      line: entry.checking
        ? 'Checking the file against the model list…'
        : `${formatStorageBytes(Math.min(entry.receivedBytes, model.totalBytes))} of ${formatStorageBytes(model.totalBytes)}`
    }
  }
  if (entry.state === 'waiting') return { label: 'Waiting', tone: 'info', line: waitingLine(view, entry.id) }
  if (entry.inUse) return { label: 'In use', tone: 'success', line: engine ?? 'Loaded now: unload it before deleting it.' }
  if (entry.failure !== null) return { label: 'Download failed', tone: 'danger', line: entry.failure }
  if (entry.state === 'downloaded') return { label: 'Downloaded', tone: 'accent', line: engine }
  if (entry.state === 'partial') {
    return {
      label: 'A file is missing',
      tone: 'warning',
      line:
        engine ??
        (model.downloadable
          ? `${entry.filesOnDisk} of ${entry.files} files are here, ${arrived} of ${formatStorageBytes(model.totalBytes)}. Resume fetches the rest.`
          : `${entry.filesOnDisk} of ${entry.files} files are here, and it can no longer be downloaded.`)
    }
  }
  if (engine !== null) return { label: 'Needs a newer engine', tone: 'warning', line: engine }
  if (!model.downloadable) {
    return { label: 'Not offered any more', tone: 'neutral', line: 'Its files can no longer be downloaded.' }
  }
  if (!entry.fits) {
    return {
      label: 'No room',
      tone: 'warning',
      line:
        view.freeBytes === null
          ? 'The drive lacks room for it.'
          : `Needs ${formatStorageBytes(entry.missingBytes)} and a little to spare; the drive has ${formatStorageBytes(view.freeBytes)} free.`
    }
  }
  if (entry.bytesOnDisk > 0) {
    return { label: 'Download not finished', tone: 'neutral', line: `${arrived} of ${formatStorageBytes(model.totalBytes)} is here. Resume fetches the rest.` }
  }
  return { label: 'Not downloaded', tone: 'neutral', line: null }
}

/** Which list of models the app holds, as the window's footer says it. */
export function localEnhancerCatalogReadLine(view: LocalEnhancerModelList): string {
  return `List ${String(view.catalog.revision ?? 1)}, as the app shipped it.`
}

/** The confirmation's words for a Delete: the model, how many of its files go and their size. */
export function localEnhancerDeleteLine(
  model: Pick<LocalEnhancerCatalogModel, 'label' | 'downloadable'>,
  entry: Pick<LocalEnhancerModelEntryState, 'bytesOnDisk' | 'filesOnDisk'>
): string {
  const size = formatStorageBytes(entry.bytesOnDisk)
  const what =
    entry.filesOnDisk === 0 ? `What it downloaded so far (${size}) is` : entry.filesOnDisk === 1 ? `Its file (${size}) is` : `Its ${entry.filesOnDisk} files (${size}) are`
  const again = model.downloadable ? ' You can download it again later.' : ' It can no longer be downloaded again.'
  return `Delete ${model.label}? ${what} removed from this computer.${again}`
}
