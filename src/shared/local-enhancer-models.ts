import {
  LOCAL_ENHANCER_ASSET_CATALOG,
  LOCAL_ENHANCER_MODEL_IDS,
  LOCAL_ENHANCER_MODELS,
  LOCAL_ENHANCER_RUNTIME_SPECS,
  type LocalEnhancerModelSpec,
  type LocalEnhancerRuntimeSpec
} from './local-enhancer'
import {
  localEnhancerCatalogFileOf,
  type LocalEnhancerCatalog,
  type LocalEnhancerCatalogEntry,
  type LocalEnhancerCatalogFile,
  type LocalEnhancerCatalogStatus
} from './local-enhancer-catalog'

/**
 * Built-in AI · Text's models as every reader sees them: the catalogue in use, turned into the
 * answers the app asks of a model id — what it is called and can do, the files it needs, how it is launched.
 *
 * MAIN holds one `LocalEnhancerModelBook` over the catalogue in use (`src/main/local-enhancer-models.ts`) and every
 * MAIN reader asks it; the renderer gets the book's `models` over `localEnhancer:catalog`. No reader outside this
 * module and the catalogue's reads the seven's static tables (`src/shared/local-enhancer.ts`) any more: they stay as
 * the seven's definition, which the catalogue must hold unchanged (`localEnhancerLegacyProblems`), and as the book
 * used before MAIN has read the catalogue (`sevenLocalEnhancerModelBook`), which answers exactly what the seven's
 * catalogue entries answer, without their pins.
 */

/** Room a model needs on the drive beyond what it still lacks, so a download never fills the drive to the byte. */
export const LOCAL_ENHANCER_DOWNLOAD_ROOM_MARGIN_BYTES = 256 * 1024 * 1024

/**
 * Whether a model that still lacks `missingBytes` fits on a drive with `freeBytes` free, by the downloads' own rule
 * (the room it lacks plus the margin). A drive that does not answer counts as having room, as the download's own check
 * does.
 */
export function localEnhancerHasRoom(missingBytes: number, freeBytes: number | null): boolean {
  return missingBytes === 0 || freeBytes === null || freeBytes >= missingBytes + LOCAL_ENHANCER_DOWNLOAD_ROOM_MARGIN_BYTES
}

/** A model of the catalogue in use, as the pickers, the dialogs and the agent read it. Third-party text throughout. */
export interface LocalEnhancerCatalogModel extends LocalEnhancerModelSpec {
  readonly description: string
  readonly status: LocalEnhancerCatalogStatus
  /** One of the seven the app shipped before the catalogue. */
  readonly legacy: boolean
  /** False when its files can no longer be downloaded (those on disk still load). */
  readonly downloadable: boolean
  /** Every file's size, summed; 0 when the app knows no pins for it (before MAIN read the catalogue). */
  readonly totalBytes: number
  /** The graphics memory it took, measured; null when no one measured it. */
  readonly memoryGb: number | null
  /** The oldest llama.cpp build it runs on. */
  readonly minBuild: string
  /** Loaded and answered on a real llama-server from exactly these files. */
  readonly tested: boolean
  /** Its projector also takes audio. */
  readonly supportsAudio: boolean
  /** The `reasoning_effort` levels its template reads. */
  readonly reasoningEfforts: readonly string[]
  /** A file the user chose on Hugging Face and the app downloaded; absent on every other model. */
  readonly fromHub?: true
}

/** A file a model needs on disk: where it lands, and how the app fetches it. */
export interface LocalEnhancerModelFile {
  /** The folder under the storage root's `models\`. */
  readonly folder: string
  readonly name: string
  /** The repository, revision, path, size and sha256 it is downloaded and checked by; null when the app knows none. */
  readonly pin: LocalEnhancerCatalogFile | null
  /**
   * A file of one of the seven: on disk, present and non-empty is enough, because it may have come from `resolve/main`
   * at an unknown time. Any other file counts only at its pinned size.
   */
  readonly legacy: boolean
}

/** Every answer about a model id, from one catalogue. */
export interface LocalEnhancerModelBook {
  /** The catalogue's revision; null for the seven's book (no catalogue read yet). */
  readonly revision: number | null
  readonly models: readonly LocalEnhancerCatalogModel[]
  /** Every id it lists, in the catalogue's order (the seven first). */
  readonly ids: readonly string[]
  model(id: string): LocalEnhancerCatalogModel | null
  /** The catalogue entry, with its pins; null for an id it does not list, and in the seven's book. */
  entry(id: string): LocalEnhancerCatalogEntry | null
  /** How it is launched; null for an id it does not list. */
  launch(id: string): LocalEnhancerRuntimeSpec | null
  /** The files it needs on disk; empty for an id it does not list. */
  files(id: string): readonly LocalEnhancerModelFile[]
}

/** A catalogue entry as the pickers and the agent read it. */
export function localEnhancerCatalogModel(entry: LocalEnhancerCatalogEntry): LocalEnhancerCatalogModel {
  const { capabilities } = entry
  return {
    id: entry.id,
    label: entry.name,
    supportsImage: capabilities.images,
    supportsVideo: capabilities.videoFrames,
    supportsThinking: capabilities.thinks,
    supportsThinkingToggle: capabilities.thinkingSwitch,
    contextLength: entry.contextLength,
    description: entry.description,
    status: entry.status,
    legacy: entry.legacy !== undefined,
    downloadable: entry.downloadable,
    totalBytes: entry.totalBytes,
    memoryGb: entry.memoryGb,
    minBuild: entry.minBuild,
    tested: entry.tested,
    supportsAudio: capabilities.audio,
    reasoningEfforts: [...capabilities.reasoningEfforts]
  }
}

/**
 * An own file as every reader of a model reads it (the pickers, the prompt writer's and the agent's
 * requests, the agent's capabilities and window). Nothing is guessed:
 * - pictures (and so a video's frames, which `/props` reports whenever it reports vision:, the section on `/props`) only
 *   when the pairing rules matched a projector with it **and** the running server, once it was loaded, said it sees (`confirmed`);
 * - a thinking switch only by the measured rule (`thinkingSwitch`: its template names `enable_thinking`), and it
 *   is never said to think on its own, so with no switch a request carries no thinking field;
 * - its context the server's `n_ctx` once loaded, else the `-c` it is launched with.
 */
export interface LocalEnhancerOwnModelInput {
  readonly id: string
  readonly name: string
  readonly bytes: number
  readonly contextLength: number
  readonly projector: boolean
  readonly thinkingSwitch: boolean
  /** The kind of folder it is in: `downloaded` is what the user chose on Hugging Face. */
  readonly folderKind?: string
  readonly confirmed: {
    readonly contextLength: number | null
    readonly vision: boolean
    readonly audio: boolean
    readonly picturesOff: boolean
  } | null
}

export function localEnhancerOwnFileModel(file: LocalEnhancerOwnModelInput): LocalEnhancerCatalogModel {
  const sees = file.projector && file.confirmed !== null && file.confirmed.vision && !file.confirmed.picturesOff
  return {
    id: file.id,
    label: file.name,
    supportsImage: sees,
    supportsVideo: sees,
    supportsThinking: false,
    supportsThinkingToggle: file.thinkingSwitch,
    contextLength: file.confirmed?.contextLength ?? file.contextLength,
    description: '',
    status: 'current',
    legacy: false,
    // Never the app's to download, change or delete.
    downloadable: false,
    totalBytes: file.bytes,
    memoryGb: null,
    minBuild: '',
    tested: false,
    supportsAudio: sees && file.confirmed?.audio === true,
    reasoningEfforts: [],
    ...(file.folderKind === 'downloaded' ? { fromHub: true as const } : {})
  }
}

/**
 * How an entry is launched: its folder (also llama-server's working folder), its model, projector and chat template,
 * and its context. One of the seven keeps the runtime's own names for it (`legacy.displayName`, `legacy.variant`),
 * which differ from the label for some; any other entry is named by its label and id.
 */
export function localEnhancerLaunchSpec(entry: LocalEnhancerCatalogEntry): LocalEnhancerRuntimeSpec {
  return {
    displayName: entry.legacy?.displayName ?? entry.name,
    variant: entry.legacy?.variant ?? entry.id,
    assetsFolder: entry.folder,
    modelFile: localEnhancerCatalogFileOf(entry, 'model')?.name ?? '',
    mmprojFile: localEnhancerCatalogFileOf(entry, 'mmproj')?.name ?? null,
    chatTemplateFile: localEnhancerCatalogFileOf(entry, 'chat_template')?.name ?? null,
    contextLength: entry.contextLength,
    supportsImages: entry.capabilities.images,
    supportsThinkingToggle: entry.capabilities.thinkingSwitch
  }
}

function bookOf(
  revision: number | null,
  rows: readonly {
    model: LocalEnhancerCatalogModel
    entry: LocalEnhancerCatalogEntry | null
    launch: LocalEnhancerRuntimeSpec
    files: readonly LocalEnhancerModelFile[]
  }[]
): LocalEnhancerModelBook {
  const byId = new Map(rows.map((row) => [row.model.id, row]))
  const models = rows.map((row) => row.model)
  return {
    revision,
    models,
    ids: models.map((model) => model.id),
    model: (id) => byId.get(id)?.model ?? null,
    entry: (id) => byId.get(id)?.entry ?? null,
    launch: (id) => byId.get(id)?.launch ?? null,
    files: (id) => byId.get(id)?.files ?? []
  }
}

const books = new WeakMap<LocalEnhancerCatalog, LocalEnhancerModelBook>()

/** The book of a catalogue (made once per catalogue object). */
export function localEnhancerModelBook(catalog: LocalEnhancerCatalog): LocalEnhancerModelBook {
  const known = books.get(catalog)
  if (known !== undefined) return known
  const book = bookOf(
    catalog.revision,
    catalog.entries.map((entry) => ({
      model: localEnhancerCatalogModel(entry),
      entry,
      launch: localEnhancerLaunchSpec(entry),
      files: entry.files.map((file) => ({
        folder: entry.folder,
        name: file.name,
        pin: file,
        legacy: entry.legacy !== undefined
      }))
    }))
  )
  books.set(catalog, book)
  return book
}

/** The seven as the catalogue's entries describe them, with nothing the static tables do not hold. */
export function sevenLocalEnhancerModels(): LocalEnhancerCatalogModel[] {
  return LOCAL_ENHANCER_MODELS.map((model) => ({
    ...model,
    description: '',
    status: 'current',
    legacy: true,
    downloadable: true,
    totalBytes: 0,
    memoryGb: null,
    minBuild: 'b8683',
    tested: false,
    supportsAudio: false,
    reasoningEfforts: []
  }))
}

let sevenBook: LocalEnhancerModelBook | null = null

/**
 * The book before MAIN has read the catalogue (and in a test that sets none): the seven, from their static tables.
 * Their labels, capabilities, folders, files and launches are the catalogue's own (a test holds them equal); it
 * knows no pins, so it downloads nothing.
 */
export function sevenLocalEnhancerModelBook(): LocalEnhancerModelBook {
  sevenBook ??= bookOf(
    null,
    sevenLocalEnhancerModels().map((model) => {
      const id = model.id as (typeof LOCAL_ENHANCER_MODEL_IDS)[number]
      return {
        model,
        entry: null,
        launch: LOCAL_ENHANCER_RUNTIME_SPECS[id],
        files: LOCAL_ENHANCER_ASSET_CATALOG[id].flatMap((asset) =>
          asset.files.map((name) => ({ folder: asset.targetFolder, name, pin: null, legacy: true }))
        )
      }
    })
  )
  return sevenBook
}
