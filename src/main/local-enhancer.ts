import { detectGraphicsBackend } from './graphics-backend'
import { driveSpace } from './drive-space'
import { findFreePort } from './fetchable-port'
import { spawn, type ChildProcess } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  createReadStream,
  createWriteStream,
  existsSync,
  readFileSync,
  readdirSync,
  statSync,
  type Dirent
} from 'node:fs'
import { lstat, mkdir, readFile, readdir, realpath, rename, rm, rmdir, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, isAbsolute, join, relative } from 'node:path'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import {
  DEFAULT_LLAMA_CPP_BUILD,
  LLAMA_CPP_BACKEND_LABELS,
  LLAMA_CPP_BUILD_TAG,
  knownLlamaCppArchives,
  llamaCppBuildOlderThan,
  llamaCppMarkerText,
  parseLlamaCppMarker,
  pickLatestLlamaCppBuild,
  pickLlamaCppArchives,
  type LlamaCppArchive,
  type LlamaCppBackend,
  type LlamaCppReleaseListing,
  type LocalEnhancerRuntimeSpec
} from '@shared/local-enhancer'
import type { LocalEnhancerCatalogFile } from '@shared/local-enhancer-catalog'
import { LOCAL_ENHANCER_DOWNLOAD_ROOM_MARGIN_BYTES, type LocalEnhancerModelBook, type LocalEnhancerModelFile } from '@shared/local-enhancer-models'
import { LOCAL_ENHANCER_LABEL } from '@shared/config'

import { formatStorageBytes } from '@shared/storage-bytes'
import { LOCAL_ENHANCER_UNLISTED_MODEL, localEnhancerModels } from './local-enhancer-models'
import { LOCAL_ENHANCER_OWN_FILE_SENTENCES, isLocalEnhancerOwnFileId } from '@shared/local-enhancer-own-files'
import type { LocalEnhancerOwnConfirmed, LocalEnhancerOwnFileSource, LocalEnhancerOwnLaunch } from './local-enhancer-own-files'

import { GenerationCancelledError, isCancel } from './providers/errors'
import { buildChildEnvironment } from './process/child-env'
import { writeServerLaunchNote } from './process/server-leftovers'
import { listProcesses, type ProcessEntry } from './process/terminal'
import { defaultKillTree, killProcessTreeById, killTreeArgs } from './process/tree-kill'
import {
  LLAMA_KEY_FILE,
  LLAMA_SERVER_EXE,
  endLlamaLeftovers,
  localEnhancerAuthHeaders,
  makeLlamaLaunchFolder,
  newLlamaServerKey,
  removeLlamaLaunchFolder,
  type LocalEnhancerServer
} from './local-enhancer-server'
import { extractZip } from './zip'

import {
  LLAMA_FAKE_LAUNCH_PATH,
  LLAMA_FAKE_STOP_PATH,
  LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL,
  localEnhancerFakeEndpoints,
  localEnhancerHonoursDeveloperServer,
  localEnhancerIsolationPolicy,
  localEnhancerNetworkProblem,
  localEnhancerTestStorageRoot,
  localEnhancerWriteProblem,
  type LocalEnhancerIsolation
} from './local-enhancer-isolation'

/**
 * The llama.cpp runtime
 * install, the GGUF model downloads, and the `llama-server` subprocess that
 * backs the Local Enhancer provider.
 *
 * ## Where it lives
 *
 * Entirely in MAIN. lists the Local Enhancer chat
 * endpoint (E21) and the binary downloads (B1–B6) as main-only. The renderer
 * never names an executable, a URL, an argument vector or a filesystem path: it
 * picks a **catalogue model id** and issues typed commands. Everything below —
 * which release tag to fetch, which host to fetch it from, where it lands, what
 * argv the server gets — is decided here.
 *
 * ## What is deliberately different from the Dart
 *
 * - **Extraction happens in Node** (`./zip`), not by shelling out to
 *   `powershell -Command Expand-Archive`, and it refuses archive entries that
 *   would write outside the target directory.
 * - **Downloads resume and are size-checked.** The Dart deletes any `.part` and
 *   restarts from zero on every attempt, and never compares what arrived
 *   against `content-length`; a truncated response was renamed over the target
 *   and then skipped forever after, because the "already present" check only
 *   asks whether the file is non-empty.
 * - **Every stage is cancellable** and a crash is surfaced rather than left to
 *   a UI that waits forever.
 * - **A second concurrent start is rejected** instead of killing the first
 *   server out from under the caller waiting on it.
 *
 * ## UI
 *
 * The config screen, the install dialog and the Chat integration sit on
 * top of this; the provider is stored as `local_enhancer`.
 *
 * ## Isolation
 *
 * One policy (`local-enhancer-isolation.ts`), read once in the constructor, before any side effect. Every
 * release read, download, write into the storage root and server start asks it: under a test's fake origin
 * the "server" is that origin (no process is started) and every host is read from it; under a test data
 * root alone llama.cpp reads "not installed" and nothing is fetched or started. Under either the default
 * storage root is inside the test's data root, never this computer's own.
 */

export const LOCAL_ENHANCER_STATES = ['idle', 'preparing', 'running', 'error'] as const

export type LocalEnhancerState = (typeof LOCAL_ENHANCER_STATES)[number]

export interface LocalEnhancerStatus {
  state: LocalEnhancerState
  statusText: string
  loadedModelId: string | null
  serverBaseUrl: string | null
  llamaBuild: string
  storageRoot: string
  /** 0–100 for a stage that can measure itself; `null` when it cannot. */
  progress: number | null
  /**
   * The revision of the catalogue in use (null: the seven's, before one was read). A change of it on
   * `localEnhancer:changed` is how the renderer's pickers learn that a newer catalogue was read.
   */
  catalogRevision: number | null
}

const SERVER_HOST = '127.0.0.1'
/** `_serverReadyTimeout`. */
const SERVER_READY_TIMEOUT_MS = 90_000
const READY_POLL_INTERVAL_MS = 500
const READY_PROBE_TIMEOUT_MS = 5_000
const LATEST_BUILD_TIMEOUT_MS = 10_000
/** `LLAMA_CPP_BUILD.txt`. */
export const LLAMA_BUILD_MARKER = 'LLAMA_CPP_BUILD.txt'
/** Where a new llama.cpp build is assembled before it replaces the installed one. */
export const LLAMA_STAGING_SUFFIX = '.staging'
/** Where the installed build waits while the new one is moved into place. */
export const LLAMA_RETIRED_SUFFIX = '.old'
/** Where the archives of a new build are downloaded, and kept until it is installed: on the drive it goes to. */
export const LLAMA_DOWNLOADS_SUFFIX = '.downloads'
/** The archives an install downloads: those left in the work folder are told by it from what else the app keeps there. */
const LLAMA_ARCHIVE_NAME = /^(?:llama-b\d+|cudart-llama)-bin-win-.+\.zip(?:\.part)?$/u
const USER_AGENT = 'ai-prompt-writer/1'

// The room rule is shared with the model list; its callers and tests keep this import.
export { LOCAL_ENHANCER_DOWNLOAD_ROOM_MARGIN_BYTES }

/** The app's sentences for a model download. A file's name is the catalogue's. */
export const LOCAL_ENHANCER_DOWNLOAD_SENTENCES = {
  noRoom: (name: string, missingBytes: number, freeBytes: number): string =>
    `There is not enough room for ${name}: it needs ${formatStorageBytes(missingBytes)} more, and a little to spare, ` +
    `and the drive has ${formatStorageBytes(freeBytes)} free. Free some space, then download it again.`,
  notDownloadable: (name: string): string =>
    `${name} can no longer be downloaded: its files are not offered any more. Its files already on this computer still load.`,
  noPins: (name: string): string =>
    `${name} cannot be downloaded yet: ${LOCAL_ENHANCER_LABEL}’s model list has not been read. Try again in a moment.`,
  wrongSize: (file: string, size: number, expected: number): string =>
    `${file} arrived with ${size} bytes, not the ${expected} the model list names.`,
  wrongHash: (file: string): string =>
    `${file} is not the file the model list names (its sha256 differs), so it was removed. Try the download again later.`,
  // The same two for a file the user chose on Hugging Face, which is held to what was declared there then.
  wrongHubSize: (file: string, size: number, expected: number): string =>
    `${file} arrived with ${size} bytes, not the ${expected} Hugging Face named when you chose it.`,
  wrongHubHash: (file: string): string =>
    `${file} is not the file Hugging Face named when you chose it (its sha256 differs), so it was removed. Try the download again later.`,
  listBusy: (name: string, sameModel = false): string =>
    sameModel
      ? `${name} is downloading in the model list. Wait for it to finish there, or cancel it there.`
      : `${name} cannot be downloaded while the model list downloads another model. Wait for it to finish, or cancel it there.`,
  // What the system or the network said names a folder or an address, so it is never shown.
  notWritten: `The model could not be written in ${LOCAL_ENHANCER_LABEL}’s model folder. Check that its drive is connected and has room, then download it again.`,
  noConnection: 'Hugging Face did not answer, or the connection dropped. What has arrived is kept: download it again to go on.'
} as const

/** The app's sentences for the model list's Delete. A model's name is the catalogue's. */
export const LOCAL_ENHANCER_DELETE_SENTENCES = {
  inUse: (name: string): string =>
    `${name} is in use. Unload it, or wait for its answer to finish, before deleting it.`,
  downloading: (name: string): string => `${name} is downloading. Cancel the download before deleting it.`,
  waiting: (name: string): string => `${name} is waiting to download. Cancel it before deleting it.`,
  outside: 'A file of that model is a link or is not in the app’s own model folder, so nothing was deleted.',
  locked: (name: string): string =>
    `A file of ${name} could not be deleted: another program may be using it. Close it and try again.`,
  deleting: (name: string): string => `${name} is being deleted. Try again once it is gone.`,
  noFolder: `${LOCAL_ENHANCER_LABEL}’s model folder is not there. Connect its drive, then delete the model again.`
} as const

/** How a download reports: a line, and for the model list the bytes of the entry and its check. */
export interface DownloadSink {
  readonly emit: (message: string, progress?: number) => void
  /** The bytes of the whole entry here so far (files already here, plus the file arriving). */
  readonly bytes?: (received: number) => void
  /** A finished file is being checked against its sha256. */
  readonly checking?: (file: string) => void
}

/** How far the runtime's install is, beside its status line: the setup page counts bytes. */
export interface LocalEnhancerInstallProgress {
  /** The bytes of all its archives here so far, the ones kept from an install that was stopped included. */
  readonly receivedBytes: number
  /** `checking` and `installing` are said of the last archive; before it, bytes are still to come. */
  readonly state: 'active' | 'checking' | 'installing'
}

export interface LocalEnhancerInstallOptions {
  /** Stops this install, and nothing else: `cancel` stops whatever is under way, whoever asked for it. */
  readonly signal?: AbortSignal
  readonly onProgress?: (progress: LocalEnhancerInstallProgress) => void
}

/** One model's files on disk (`LocalEnhancerRuntime.modelDiskState`). */
export interface LocalEnhancerModelDiskState {
  readonly files: number
  readonly present: number
  readonly bytesOnDisk: number
  readonly missingBytes: number
}

/**
 * The app's sentences for the llama.cpp install and the launch. A model's name is the catalogue's;
 * llama-server's own words stay in its log, never in a sentence.
 */
export const LOCAL_ENHANCER_LAUNCH_SENTENCES = {
  needsNewerBuild: (name: string, minBuild: string, build: string): string =>
    `${name} needs llama.cpp ${minBuild} or newer, and ${LOCAL_ENHANCER_LABEL} is set to ${build}. ` +
    'Clear the build tag in its settings to follow the app, or pin a newer build.',
  exitedWhileStarting: (name: string, code: number | null): string =>
    `${name} could not be loaded: llama-server exited unexpectedly while starting (code ${String(code)}). ` +
    'It may not fit in this computer’s memory: close other programs that use the graphics card, or choose a smaller model.',
  /** Added for a file run by its header alone, whose kind of model the build may not know. */
  mayBeUnknown: (build: string): string =>
    `Or llama.cpp ${build} does not know this kind of model yet: a newer build, or another model, may run.`,
  /** Llama-server takes the key of its own launch, so whoever refuses it is another program on that port. */
  keyRefused: (name: string): string =>
    `${name} could not be loaded: another program answered in llama-server’s place. Load the model again.`,
  noBackendBuild: (build: string, backend: LlamaCppBackend): string =>
    `llama.cpp release ${build} has no Windows ${LLAMA_CPP_BACKEND_LABELS[backend]} build.`,
  archiveWrongSize: (file: string, size: number, expected: number): string =>
    `${file} arrived with ${size} bytes, not the ${expected} its llama.cpp release lists.`,
  archiveWrongHash: (file: string): string =>
    `${file} is not the file its llama.cpp release published (its sha256 differs), so it was removed. Try the install again later.`
} as const

/**
 * What a downloaded file is held to before its `.part` is renamed: its pinned size and sha256 (lower-case hex).
 * `source` names who listed them, for the sentence a mismatch gets: the model list (default) or a llama.cpp release.
 */
export interface ExpectedDownload {
  readonly size: number
  readonly sha256: string
  readonly source?: 'catalog' | 'release' | 'hub'
}

/** A download whose bytes are not the pinned ones: never retried, since the same address gives the same bytes. */
class WrongFileError extends Error {}

/** A file the server will not give (401, 403, 404): asking again at once changes nothing. Its part is kept. */
class RefusedFileError extends Error {}

/** A folder Windows holds open, because a program still runs from it. */
class FolderInUseError extends Error {}

/** The sentence of a file whose bytes are too few or too many, by who named its size. */
function wrongSizeSentence(label: string, size: number, expected: ExpectedDownload): string {
  if (expected.source === 'release') return LOCAL_ENHANCER_LAUNCH_SENTENCES.archiveWrongSize(label, size, expected.size)
  if (expected.source === 'hub') return LOCAL_ENHANCER_DOWNLOAD_SENTENCES.wrongHubSize(label, size, expected.size)
  return LOCAL_ENHANCER_DOWNLOAD_SENTENCES.wrongSize(label, size, expected.size)
}

function wrongHashSentence(label: string, expected: ExpectedDownload): string {
  if (expected.source === 'release') return LOCAL_ENHANCER_LAUNCH_SENTENCES.archiveWrongHash(label)
  return expected.source === 'hub' ? LOCAL_ENHANCER_DOWNLOAD_SENTENCES.wrongHubHash(label) : LOCAL_ENHANCER_DOWNLOAD_SENTENCES.wrongHash(label)
}

/** The models chosen on Hugging Face (`HubDownloads`): their files as a book by own ids, and their records. */
export interface LocalEnhancerHubSource {
  readonly book: LocalEnhancerModelBook
  /** Makes sure a choice's record is on the disk, writing it again when it went with its folder. */
  keep(id: string): Promise<void>
  forget(id: string): Promise<void>
}

/**
 * `_resolveEnvLlamaServer` — checked
 * **before** any download, so a developer with a local build never pays for a
 * 400 MB fetch.
 */
export const LLAMA_SERVER_ENV_KEYS = ['AI_PROMPT_WRITER_LLAMA_SERVER_PATH'] as const

export interface LocalEnhancerEndpoints {
  huggingFace: string
  llamaReleases: string
  githubApi: string
}

export const DEFAULT_ENDPOINTS: LocalEnhancerEndpoints = {
  huggingFace: 'https://huggingface.co',
  llamaReleases: 'https://github.com/ggml-org/llama.cpp/releases/download',
  githubApi: 'https://api.github.com'
}

/**
 * The only origins this runtime will fetch from. A download URL is built here,
 * never supplied by a caller, but the assertion is cheap and it turns a future
 * mistake — a catalogue entry carrying a full URL, a redirect chain rewritten
 * by hand — into a refusal rather than an arbitrary-host fetch from MAIN.
 */
export const DEFAULT_DOWNLOAD_ORIGINS: readonly string[] = [
  'https://huggingface.co',
  'https://cdn-lfs.huggingface.co',
  'https://cdn-lfs-us-1.huggingface.co',
  'https://github.com',
  'https://objects.githubusercontent.com',
  'https://api.github.com'
]

export function assertAllowedDownloadUrl(url: string, origins: readonly string[]): URL {
  let parsed: URL
  try {
    parsed = new URL(url)
  } catch {
    throw new Error(`Refusing a malformed download URL: ${url}`)
  }
  if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
    throw new Error(`Refusing a non-HTTP download URL: ${url}`)
  }
  if (!origins.includes(parsed.origin)) {
    throw new Error(`Refusing a download from an unexpected host: ${parsed.origin}`)
  }
  return parsed
}

/** `work`'s result, or the signal's reason as soon as it aborts. The work itself is not stopped, only no longer waited for. */
function untilAborted<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => reject(signal.reason instanceof Error ? signal.reason : new GenerationCancelledError())
    if (signal.aborted) return onAbort()
    signal.addEventListener('abort', onAbort, { once: true })
    work.then(resolve, reject).finally(() => signal.removeEventListener('abort', onAbort))
  })
}

// The tree kill lives in the shared process layer now; re-exported so this
// module's callers and tests keep their import.
export { defaultKillTree, killTreeArgs }

export interface LocalEnhancerRuntimeOptions {
  /** `llama_cpp_build` from config; empty or absent means the pinned default. */
  llamaBuild?: string | null
  /** `llama_cpp_backend` from config; null or absent means the computer's own (`detectBackendImpl`). */
  llamaBackend?: LlamaCppBackend | null
  /**
   * The backend this computer takes: sd.cpp's rule (`detectGraphicsBackend`: NVIDIA's driver DLL, else the
   * Vulkan loader, else the CPU) on a real launch; CUDA under a test's isolation, so no test depends on its machine.
   */
  detectBackendImpl?: () => LlamaCppBackend
  /**
   * The archives the app knows for a build and backend without reading its release: the default builds'
   * pinned archives with their digests (`knownLlamaCppArchives`) on a real launch. Under a test's fake origin none,
   * because the fake's archives are its own, so they and their digests always come from its release listing.
   */
  knownArchives?: (build: string, backend: LlamaCppBackend) => readonly LlamaCppArchive[] | null
  /** The resolved `local_enhancer_storage_mode` root; `null` = the default. */
  storageRoot?: string | null
  /** Replaces the `%LOCALAPPDATA%` resolution. Injected by tests. */
  defaultStorageRoot?: string
  /** Where the server's log is written. */
  workDir?: string
  /** The folder each launch's own folder (its key file) is made in; the system's temp folder by default. */
  tempRoot?: string
  /** A launch's key (`newLlamaServerKey`). */
  randomKey?: () => string
  /** The processes of this computer, and the end of one, for the sweep of a crashed run's server. */
  listProcessesImpl?: () => Promise<readonly ProcessEntry[]>
  killProcessByIdImpl?: (pid: number) => Promise<void>
  /** This app's process id and program, for the launch note. */
  pid?: number
  execPath?: string
  env?: NodeJS.ProcessEnv
  fetchImpl?: typeof fetch
  spawnImpl?: (file: string, args: string[], cwd: string) => ChildProcess
  extractZipImpl?: (zipPath: string, targetDir: string, signal?: AbortSignal) => Promise<unknown>
  findFreePortImpl?: () => Promise<number>
  killTreeImpl?: (child: ChildProcess) => void
  now?: () => number
  onStatus?: (status: LocalEnhancerStatus) => void
  readyTimeoutMs?: number
  readyPollIntervalMs?: number
  /** Total attempts per file, the first one included. */
  downloadAttempts?: number
  downloadOrigins?: readonly string[]
  endpoints?: Partial<LocalEnhancerEndpoints>
  /** The isolation policy; read from `env` by default. */
  isolation?: LocalEnhancerIsolation
  /** The models it knows: MAIN's catalogue in use by default (`localEnhancerModels`). */
  models?: () => LocalEnhancerModelBook
  /** The drive's free space before a model download (`statfs`); null means it did not answer, and the download goes on. */
  driveSpaceImpl?: (folder: string) => Promise<{ readonly free: number } | null>
  /** A downloaded file's sha256, lower-case hex; cancellable by the signal. */
  hashFileImpl?: (path: string, signal: AbortSignal) => Promise<string>
  /** The user's own GGUF files MAIN lists; none by default (the domain sets them, `setOwnFiles`). */
  ownFiles?: LocalEnhancerOwnFileSource | null
}

/**
 * What llama-server is started with, for a catalogue entry or an own file: the model, its projector and
 * chat template (absolute paths), the context, and the name the app's sentences use. The folder it runs in is the
 * launch's own: never the model's, the user's or LM Studio's.
 */
interface ServerPlan {
  readonly name: string
  /** The log file's tag: a catalogue id, or an own id with its colon made safe for a file name. */
  readonly logTag: string
  readonly modelPath: string
  readonly projectorPath: string | null
  readonly chatTemplatePath: string | null
  readonly contextLength: number
}

/** A start that ended because llama-server exited while starting (its message the app's own sentence). */
class ServerExitedWhileStarting extends Error {}

/** `GET /props` of a started server: its window and what it takes, best effort. */
const PROPS_TIMEOUT_MS = 3_000

export class LocalEnhancerRuntime {
  private state: LocalEnhancerState = 'idle'
  /** `_statusText`'s initial value. */
  private statusText = 'No model loaded.'
  private progress: number | null = null
  private loadedModelId: string | null = null
  private child: ChildProcess | null = null
  /** The address and the key of the server now up (or starting); null when there is none. */
  private currentServer: LocalEnhancerServer | null = null
  /** Settles once the last started process has gone and its launch folder, with the key, is removed. */
  private launchCleared: Promise<void> = Promise.resolve()
  /** The sweep of a crashed run's servers (`endLeftovers`); the first start waits for it. */
  private leftoversSwept: Promise<void> = Promise.resolve()
  /**
   * True while a test's fake origin stands in for the started server. `child` stays null then:
   * every "is a server up" question asks `hasServer`, which counts either.
   */
  private fakeServing = false
  private logStream: ReturnType<typeof createWriteStream> | null = null
  private inFlight: Promise<void> | null = null
  /** How far the runtime's install is, and who asked to hear it. */
  private installReading: LocalEnhancerInstallProgress | null = null
  private installListener: ((progress: LocalEnhancerInstallProgress) => void) | null = null
  private controller: AbortController | null = null
  /** The old server process going away. A new one is not started until it has. */
  private exiting: Promise<void> | null = null
  /** The one load `ensureServerReady` is running for however many requests asked. */
  private ensuring: Promise<LocalEnhancerServer | null> | null = null
  /** The model a load is preparing, and the one the model list's queue is downloading. */
  private loadingModelId: string | null = null
  private listDownloadId: string | null = null
  /** The model the model list is deleting now: no load of it starts meanwhile. */
  private deletingModelId: string | null = null
  /** True while the load in flight was started by a request, not from the dialog. */
  private loadStartedByRequest = false
  /** Chat, Bulk Analysis and pipeline requests that have begun and not ended. */
  private activeRequests = 0
  /**
   * How often the runtime was brought down: a start that waited through one gives up. A count and not
   * an end, because an update that does not install leaves the app running and the next request starts a server again.
   */
  private disposals = 0
  private llamaBuildOverride: string | null
  private llamaBackendOverride: LlamaCppBackend | null
  private detected: LlamaCppBackend | null = null
  private storageRootOverride: string | null

  private readonly defaultStorageRoot: string
  private readonly workDir: string
  private readonly tempRoot: string
  private readonly randomKey: () => string
  private readonly listProcessesImpl: () => Promise<readonly ProcessEntry[]>
  private readonly killProcessByIdImpl: (pid: number) => Promise<void>
  private readonly pid: number
  private readonly execPath: string
  private readonly env: NodeJS.ProcessEnv
  private readonly fetchImpl: typeof fetch
  private readonly spawnImpl: (file: string, args: string[], cwd: string) => ChildProcess
  private readonly extractZipImpl: (
    zipPath: string,
    targetDir: string,
    signal?: AbortSignal
  ) => Promise<unknown>
  private readonly findFreePortImpl: () => Promise<number>
  private readonly killTreeImpl: (child: ChildProcess) => void
  private readonly now: () => number
  private readonly onStatus: ((status: LocalEnhancerStatus) => void) | null
  private readonly readyTimeoutMs: number
  private readonly readyPollIntervalMs: number
  private readonly downloadAttempts: number
  private readonly downloadOrigins: readonly string[]
  private readonly endpoints: LocalEnhancerEndpoints
  private readonly policy: LocalEnhancerIsolation
  private readonly models: () => LocalEnhancerModelBook
  private readonly driveSpaceImpl: (folder: string) => Promise<{ readonly free: number } | null>
  private readonly hashFileImpl: (path: string, signal: AbortSignal) => Promise<string>
  private readonly detectBackendImpl: () => LlamaCppBackend
  private readonly knownArchives: (build: string, backend: LlamaCppBackend) => readonly LlamaCppArchive[] | null
  private ownFiles: LocalEnhancerOwnFileSource | null
  /** What the user chose on Hugging Face (set when the Local Enhancer's domain registers). */
  private hub: LocalEnhancerHubSource | null = null

  constructor(options: LocalEnhancerRuntimeOptions = {}) {
    this.env = options.env ?? process.env
    // First, before anything else is resolved: what this launch may touch.
    this.policy = options.isolation ?? localEnhancerIsolationPolicy(this.env)
    this.llamaBuildOverride = normalizeOverride(options.llamaBuild)
    this.llamaBackendOverride = options.llamaBackend ?? null
    this.storageRootOverride = normalizeOverride(options.storageRoot)
    this.defaultStorageRoot =
      options.defaultStorageRoot ??
      // Under a test data root, a folder inside it: a test launch never reads or writes this computer's root.
      localEnhancerTestStorageRoot(this.policy) ??
      join(
        this.env['LOCALAPPDATA'] ?? this.env['APPDATA'] ?? tmpdir(),
        'ai_prompt_writer',
        'local_enhancer'
      )
    this.workDir = options.workDir ?? tmpdir()
    this.tempRoot = options.tempRoot ?? tmpdir()
    this.randomKey = options.randomKey ?? newLlamaServerKey
    this.listProcessesImpl =
      options.listProcessesImpl ?? (() => listProcesses(buildChildEnvironment({ base: this.env })))
    this.killProcessByIdImpl = options.killProcessByIdImpl ?? killProcessTreeById
    this.pid = options.pid ?? process.pid
    this.execPath = options.execPath ?? process.execPath
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch
    this.spawnImpl =
      options.spawnImpl ?? ((file, args, cwd) => spawn(file, args, { cwd, shell: false }))
    this.extractZipImpl =
      options.extractZipImpl ??
      ((zip, target, signal) =>
        extractZip(zip, target, signal === undefined ? {} : { signal }))
    this.findFreePortImpl = options.findFreePortImpl ?? findFreePort
    this.killTreeImpl = options.killTreeImpl ?? defaultKillTree
    this.now = options.now ?? ((): number => Date.now())
    this.onStatus = options.onStatus ?? null
    this.readyTimeoutMs = options.readyTimeoutMs ?? SERVER_READY_TIMEOUT_MS
    this.readyPollIntervalMs = options.readyPollIntervalMs ?? READY_POLL_INTERVAL_MS
    this.downloadAttempts = options.downloadAttempts ?? 3
    const fakeEndpoints = localEnhancerFakeEndpoints(this.policy)
    this.downloadOrigins =
      options.downloadOrigins ?? (this.policy.mode === 'fake' ? [this.policy.origin] : DEFAULT_DOWNLOAD_ORIGINS)
    this.endpoints = { ...DEFAULT_ENDPOINTS, ...fakeEndpoints, ...options.endpoints }
    this.models = options.models ?? localEnhancerModels
    this.driveSpaceImpl = options.driveSpaceImpl ?? driveSpace
    this.hashFileImpl = options.hashFileImpl ?? sha256File
    this.detectBackendImpl =
      options.detectBackendImpl ?? (this.policy.mode === 'real' ? (): LlamaCppBackend => detectGraphicsBackend() : () => 'cuda')
    this.knownArchives = options.knownArchives ?? (this.policy.mode === 'fake' ? () => null : knownLlamaCppArchives)
    this.ownFiles = options.ownFiles ?? null
  }

  /** The user's own files this runtime may launch (set when the Local Enhancer's domain registers). */
  setOwnFiles(source: LocalEnhancerOwnFileSource | null): void {
    this.ownFiles = source
  }

  /** The models chosen on Hugging Face, which this runtime downloads, checks and deletes by their records. */
  setHubDownloads(source: LocalEnhancerHubSource | null): void {
    this.hub = source
  }

  // ── Public state ──────────────────────────────────────────

  status(): LocalEnhancerStatus {
    return {
      state: this.state,
      statusText: this.statusText,
      loadedModelId: this.loadedModelId,
      serverBaseUrl: this.serverBaseUrl,
      llamaBuild: this.llamaBuild,
      storageRoot: this.storageRoot,
      progress: this.progress,
      catalogRevision: this.models().revision
    }
  }

  /** Pushes the status as it is now (after the catalogue in use changed). */
  announce(): void {
    this.onStatus?.(this.status())
  }

  /** The isolation policy this launch runs under. */
  get isolation(): LocalEnhancerIsolation {
    return this.policy
  }

  /**
   * The storage root used when the user chose none: `%LOCALAPPDATA%\ai_prompt_writer\local_enhancer`,
   * or under a test data root a folder inside it. sd.cpp is handed the same, so the two never part.
   */
  get defaultRoot(): string {
    return this.defaultStorageRoot
  }

  /** A server is up: the process this runtime started, or a test's fake origin standing in for it. */
  private get hasServer(): boolean {
    return this.child !== null || this.fakeServing
  }

  /** `isRunning`. */
  get isRunning(): boolean {
    return this.state === 'running' && this.hasServer
  }

  /** `serverBaseUrl`. Under a fake origin, that origin. The status carries it: no key. */
  get serverBaseUrl(): string | null {
    return this.server?.baseUrl ?? null
  }

  /**
   * The server to ask and the key it answers, for MAIN's own requests only. Never put it, or its key, in the
   * status, a log or anything that crosses the IPC bridge.
   */
  get server(): LocalEnhancerServer | null {
    return this.hasServer ? this.currentServer : null
  }

  /** `_llamaBuild`. */
  get llamaBuild(): string {
    return this.llamaBuildOverride ?? DEFAULT_LLAMA_CPP_BUILD
  }

  /** `storageRootDisplay`. */
  get storageRoot(): string {
    return this.storageRootOverride ?? this.defaultStorageRoot
  }

  get modelsRoot(): string {
    return join(this.storageRoot, 'models')
  }

  get runtimeRoot(): string {
    return join(this.storageRoot, 'runtime')
  }

  get llamaRoot(): string {
    return join(this.runtimeRoot, 'llama_cpp')
  }

  /** `setLlamaCppBuild`. */
  setLlamaCppBuild(build: string | null): void {
    this.llamaBuildOverride = normalizeOverride(build)
  }

  /** The backend this computer takes, detected once. */
  get detectedBackend(): LlamaCppBackend {
    this.detected ??= this.detectBackendImpl()
    return this.detected
  }

  /** The backend the build is installed and run for: the user's choice, else the detected one. */
  get llamaBackend(): LlamaCppBackend {
    return this.llamaBackendOverride ?? this.detectedBackend
  }

  /** Null follows the computer. A change installs that backend's build on the next load. */
  setLlamaCppBackend(backend: LlamaCppBackend | null): void {
    this.llamaBackendOverride = backend
  }

  /** `setStorageRoot`. */
  setStorageRoot(root: string | null): void {
    this.storageRootOverride = normalizeOverride(root)
  }

  /**
   * `isModelDownloaded`, for any model of the catalogue in use:
   * every file it needs is on disk (`fileOnDisk`, the one rule the downloads and a request's start also use).
   */
  isModelDownloaded(modelId: string): boolean {
    // An own file is on disk while MAIN lists it (its files are looked at again when it loads).
    if (isLocalEnhancerOwnFileId(modelId)) return (this.ownFiles?.listed(modelId) ?? null) !== null
    const files = this.models().files(modelId)
    return files.length > 0 && files.every((file) => this.fileOnDisk(file))
  }

  /**
   * Whether one file a model needs is on disk. A file of the seven counts when present and non-empty, as it always
   * did: it may have come from `resolve/main` at an unknown time, so it is never held to today's pin. Any other file
   * counts only at its pinned size, which a download the app made was checked against (sha256 included).
   */
  private fileOnDisk(file: LocalEnhancerModelFile): boolean {
    const path = join(this.modelsRoot, file.folder, file.name)
    try {
      const info = statSync(path)
      if (!info.isFile()) return false
      return file.legacy || file.pin === null ? info.size > 0 : info.size === file.pin.size
    } catch {
      return false
    }
  }

  /**
   * `isLlamaCppInstalled`. Under a test data root with no fake origin it is
   * never installed, whatever is on the disk; under a fake origin the test's own root decides.
   */
  isLlamaCppInstalled(): boolean {
    if (this.policy.mode === 'off') return false
    const marker = join(this.llamaRoot, LLAMA_BUILD_MARKER)
    if (!existsSync(marker)) return false
    try {
      // Synchronous, like the Dart getter it ports; the marker is a dozen bytes. It names the backend
      // too, and a marker that names none is the CUDA build it always was.
      return markerNames(readFileSync(marker, 'utf8'), this.llamaBuild, this.llamaBackend, this.llamaBackendOverride !== null)
    } catch {
      return false
    }
  }

  // ── Public lifecycle ──────────────────────────────────────

  /** `ensureLlamaCppRuntime`. */
  async ensureLlamaCppRuntime(options: LocalEnhancerInstallOptions = {}): Promise<void> {
    return this.exclusive(async (own) => {
      const signal = options.signal === undefined ? own : AbortSignal.any([own, options.signal])
      this.installListener = options.onProgress ?? null
      this.setState('preparing', 'Installing llama.cpp runtime…')
      try {
        await this.installLlamaCpp(signal)
        this.setState('idle', 'llama.cpp runtime is ready.')
      } catch (error) {
        this.failOrCancel(error, (message) => `Failed: ${message}`)
      } finally {
        this.installListener = null
      }
    })
  }

  /** How far the install under way is, whoever asked for it; null while its archives are not known, or none runs. */
  get installProgress(): LocalEnhancerInstallProgress | null {
    return this.installReading
  }

  private noteInstall(progress: LocalEnhancerInstallProgress): void {
    this.installReading = progress
    this.installListener?.(progress)
  }

  /**
   * `loadModel`: download assets, install
   * the runtime, start the server, wait until it answers.
   */
  async loadModel(modelId: string): Promise<void> {
    // An own file is loaded where it is: nothing is downloaded for it, and no build is asked of it.
    if (isLocalEnhancerOwnFileId(modelId)) return this.loadOwnFile(modelId)
    // Any model the catalogue in use lists, refused before anything is stopped, fetched or started.
    const book = this.models()
    const launch = book.launch(modelId)
    if (launch === null) throw new Error(LOCAL_ENHANCER_UNLISTED_MODEL)
    // A build older than the entry needs is refused here, before anything is stopped or fetched. The
    // developer's own llama-server names no build, so it is not held to one.
    const minBuild = this.newerBuildNeeded(modelId)
    if (minBuild !== null) {
      throw new Error(LOCAL_ENHANCER_LAUNCH_SENTENCES.needsNewerBuild(launch.displayName, minBuild, this.llamaBuild))
    }
    if (this.loadedModelId === modelId && this.isRunning) {
      this.emit('Model already loaded and ready.')
      return
    }
    // A model whose files are being deleted is neither loaded nor fetched again meanwhile.
    if (this.deletingModelId === modelId) {
      throw new Error(LOCAL_ENHANCER_DELETE_SENTENCES.deleting(this.models().model(modelId)?.label ?? launch.displayName))
    }
    // One writer per part. While the model list downloads, a load that would fetch a file waits for it.
    if (this.listDownloadId !== null && !this.isModelDownloaded(modelId)) {
      throw new Error(LOCAL_ENHANCER_DOWNLOAD_SENTENCES.listBusy(launch.displayName, this.listDownloadId === modelId))
    }
    return this.exclusive(async (signal) => {
      // Held from the first moment (`holdsModel`), so a Delete cannot pass while the old server stops.
      this.loadingModelId = modelId
      try {
        await this.stopServer()
      } catch (error) {
        this.loadingModelId = null
        throw error
      }
      this.loadedModelId = null
      this.setState('preparing', `Loading ${launch.displayName}…`)
      try {
        // A test data root with no fake origin loads nothing (it needs a runtime it never has).
        if (this.policy.mode === 'off') throw new Error(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
        // A failed download is said in the app's words here too, as in the model list.
        await this.downloadModelFiles(modelId, book, signal).catch((error: unknown): never => {
          if (isCancel(error)) throw error
          throw new Error(localEnhancerDownloadFailure(error), { cause: error })
        })
        const llamaServerPath = await this.installLlamaCpp(signal)
        await this.startServer(modelId, launch, llamaServerPath, signal)
        this.loadedModelId = modelId
        this.setState('running', `Loaded: ${launch.displayName}`)
      } catch (error) {
        await this.stopServer()
        this.loadedModelId = null
        this.failOrCancel(error, (message) => `Error: ${message}`)
      } finally {
        this.loadingModelId = null
      }
    })
  }

  /**
   * An own file's load. Its files are looked at again first (`prepare`: still listed, still as listed),
   * then llama.cpp is installed if it is not (the dialog's load, as for any model), and llama-server is started with
   * the file in place: `-m` it, `--mmproj` its paired projector, `-c` the measured, no chat template file (the file's
   * own template), the usual arguments otherwise, in a folder of the app's. Once it answers, its `/props` (window
   * and modalities) is kept as the file's confirmed facts. A projector the server refuses is no failed load: the file
   * is started again without it, with its pictures off.
   *
   * The look at its files is part of the load, so Cancel, a stopped request and the quit reach it: a
   * walk of a slow or unreachable drive can take as long as a download. Nothing has been stopped by then, so a model
   * already running stays as it was.
   */
  private async loadOwnFile(modelId: string): Promise<void> {
    const source = this.ownFiles
    if (source === null) throw new Error(LOCAL_ENHANCER_OWN_FILE_SENTENCES.gone)
    this.assertNotDeleting(modelId)
    return this.exclusive(async (signal) => {
      const prepared = await untilAborted(source.prepare(modelId), signal).catch((error: unknown): never => {
        if (!this.isRunning && isCancel(error)) this.setState('idle', 'Cancelled.')
        throw error
      })
      if (!prepared.ok) throw new Error(prepared.problem)
      const launch = prepared.launch
      if (this.loadedModelId === modelId && this.isRunning) {
        this.emit('Model already loaded and ready.')
        return
      }
      // A Delete may have begun while its files were looked at; from the next line on, one is refused.
      this.assertNotDeleting(modelId)
      this.loadingModelId = modelId
      try {
        await this.stopServer()
      } catch (error) {
        this.loadingModelId = null
        throw error
      }
      this.loadedModelId = null
      this.setState('preparing', `Loading ${launch.name}…`)
      try {
        if (this.policy.mode === 'off') throw new Error(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
        const llamaServerPath = await this.installLlamaCpp(signal)
        const confirmed = await this.startOwnServer(launch, llamaServerPath, signal)
        source.confirm(modelId, confirmed)
        this.loadedModelId = modelId
        this.setState('running', confirmed.picturesOff ? `Loaded: ${launch.name} (pictures off)` : `Loaded: ${launch.name}`)
      } catch (error) {
        await this.stopServer()
        this.loadedModelId = null
        this.failOrCancel(error, (message) => `Error: ${message}`)
      } finally {
        this.loadingModelId = null
      }
    })
  }

  /** A model from Hugging Face whose files are being deleted is not loaded meanwhile. */
  private assertNotDeleting(modelId: string): void {
    if (this.deletingModelId !== modelId) return
    throw new Error(LOCAL_ENHANCER_DELETE_SENTENCES.deleting(this.bookOf(modelId).model(modelId)?.label ?? LOCAL_ENHANCER_LABEL))
  }

  /** Starts an own file (its projector dropped when the server will not take it) and reads what the server says. */
  private async startOwnServer(
    launch: LocalEnhancerOwnLaunch,
    llamaServerPath: string,
    signal: AbortSignal
  ): Promise<LocalEnhancerOwnConfirmed> {
    const plan: ServerPlan = {
      name: launch.name,
      logTag: launch.id.replace(/[^A-Za-z0-9_-]/gu, '_'),
      modelPath: launch.modelPath,
      projectorPath: launch.projectorPath,
      chatTemplatePath: null,
      contextLength: launch.contextLength
    }
    let refused = false
    // Any repository's file can be here, so memory is not the only likely reason.
    const explained = (error: unknown): never => {
      if (!(error instanceof ServerExitedWhileStarting)) throw error
      throw new ServerExitedWhileStarting(`${error.message} ${LOCAL_ENHANCER_LAUNCH_SENTENCES.mayBeUnknown(this.llamaBuild)}`)
    }
    try {
      await this.launchServer(plan, llamaServerPath, signal)
    } catch (error) {
      if (!(error instanceof ServerExitedWhileStarting) || plan.projectorPath === null || signal.aborted) return explained(error)
      refused = true
      this.emit(`${launch.name}’s projector was not accepted; starting it without pictures…`)
      await this.launchServer({ ...plan, projectorPath: null }, llamaServerPath, signal).catch(explained)
    }
    const props = await this.readProps(signal)
    const given = launch.projectorPath !== null && !refused
    // Pictures are off only when the server refused the projector or said it takes none. A `/props` read that failed
    // says nothing: the header's pairing stands, and nothing more is claimed.
    const vision = props === null ? given : given && props.vision
    return {
      contextLength: props?.contextLength ?? null,
      vision,
      audio: given && (props?.audio ?? false),
      picturesOff: refused || (launch.projectorPath !== null && props !== null && !props.vision)
    }
  }

  /** `GET /props` of the server now up: `default_generation_settings.n_ctx` and `modalities`; null when it does not say. */
  private async readProps(
    signal: AbortSignal
  ): Promise<{ readonly contextLength: number | null; readonly vision: boolean; readonly audio: boolean } | null> {
    const server = this.server
    if (server === null) return null
    try {
      const response = await withTimeout(
        this.fetchImpl(`${server.baseUrl}/props`, { headers: localEnhancerAuthHeaders(server), signal }),
        PROPS_TIMEOUT_MS
      )
      if (response.status !== 200) return null
      const body: unknown = await response.json()
      if (typeof body !== 'object' || body === null) return null
      const record = body as Record<string, unknown>
      const settings = record['default_generation_settings']
      const nCtx =
        typeof settings === 'object' && settings !== null ? (settings as Record<string, unknown>)['n_ctx'] : undefined
      const modalities = record['modalities']
      const modality = (key: string): boolean =>
        typeof modalities === 'object' && modalities !== null && (modalities as Record<string, unknown>)[key] === true
      return {
        contextLength: typeof nCtx === 'number' && Number.isInteger(nCtx) && nCtx > 0 ? nCtx : null,
        vision: modality('vision'),
        audio: modality('audio')
      }
    } catch {
      signal.throwIfAborted()
      return null
    }
  }

  /**
   * `ensureServerReady`: the running server (its base
   * URL and, its key), starting `modelId` first if nothing is up.
   *
   * This is what makes "auto-unload after enhance" usable. The model is freed after every
   * request, so the next one has to be able to bring it back; without this the second chat
   * message, and every Bulk Analysis image after the first, failed with "Local Enhancer is
   * not running" until the user reloaded the model by hand.
   *
   * A failure to load is a `null`, which the caller reports as "not running", as before.
   * A server that is already up is used whatever model it holds, as in the Dart.
   *
   * Three things the Dart does not need to say:
   *
   * - **Requests share one load.** Several can ask at once (two chat models, a pipeline's
   *   stages); a second `loadModel` would be refused by `exclusive` and that request would
   *   fail. They all wait on the same promise instead.
   * - **A load already in flight is joined, and an unload is waited out.** Asked while the
   *   dialog's own load is running, this waits for it and uses its server. Asked while the
   *   previous request's auto-unload is still stopping the process, it waits for that
   *   process to be gone before starting another.
   * - **A request never starts a download**. The Dart's `loadModel`
   *   would fetch llama.cpp and the model's weights here. Gigabytes should not start
   *   arriving because a message was sent: if either is missing this answers `null` and
   *   the install and download dialogs remain the only way to fetch them.
   */
  ensureServerReady(modelId: string): Promise<LocalEnhancerServer | null> {
    if (this.isRunning) return Promise.resolve(this.server)
    if (modelId.length === 0) return Promise.resolve(null)
    this.ensuring ??= this.startForRequest(modelId).finally(() => {
      this.ensuring = null
    })
    return this.ensuring
  }

  private async startForRequest(modelId: string): Promise<LocalEnhancerServer | null> {
    // Whether anyone still waits for this start once the load or the exit it waited for is over. The
    // requests that asked may have been stopped meanwhile, or the app may be quitting.
    const asked = this.activeRequests > 0
    const disposals = this.disposals
    try {
      // The dialog's load, if one is running: its outcome is read below, not here.
      if (this.inFlight !== null) await this.inFlight.catch(() => undefined)
      if (this.exiting !== null) await this.exiting
      if (this.isRunning) return this.server
      if (this.disposals !== disposals || (asked && this.activeRequests === 0)) return null

      // An own file is started only while it is listed and still as it was listed, which its load looks at
      // (there and not here, so a request stopped meanwhile stops it).
      const own = isLocalEnhancerOwnFileId(modelId)
      if (!own && this.models().launch(modelId) === null) return null
      if (this.deletingModelId === modelId) return null
      const runtimeInstalled = this.resolveEnvLlamaServer() !== null || this.isLlamaCppInstalled()
      if (!runtimeInstalled || (!own && !this.isModelDownloaded(modelId))) return null

      this.loadStartedByRequest = true
      try {
        await this.loadModel(modelId)
      } finally {
        this.loadStartedByRequest = false
      }
      return this.server
    } catch {
      return null
    }
  }

  /**
   * Marks one request against the server as begun, and returns the function that ends it.
   *
   * `local_enhancer_auto_unload` frees the model when the **last** request in flight ends, however
   * it ended: answered, failed or stopped (where the unload is
   * in a `finally`). Counting requests is what keeps one finishing from pulling the server
   * out from under another that is still waiting on it.
   *
   * The returned function may be called more than once and never throws.
   */
  beginRequest(): (outcome: { cancelled: boolean; autoUnload: boolean }) => Promise<void> {
    this.activeRequests += 1
    let ended = false
    return async ({ cancelled, autoUnload }) => {
      if (ended) return
      ended = true
      this.activeRequests -= 1
        if (this.activeRequests > 0) return

      if (this.inFlight !== null) {
        // A load is still running. One this request started is abandoned with it; one
        // started from the dialog is the user's and is left alone either way.
        if (cancelled && this.loadStartedByRequest) this.cancel()
        return
      }
      if (!autoUnload) return
      try {
        await this.unloadModel()
      } catch {
        // Unloading is housekeeping; it must not turn an answer into an error.
      }
    }
  }

  /**
   * Unloads the model for a local generation, only when nothing but the asking agent run holds
   * the server (one request at most, its own) and no load is under way. Another conversation, the
   * prompt writer or a pipeline still using it keeps it loaded. The next request loads it again
   * (`ensureServerReady`). Resolves to whether it unloaded.
   */
  async unloadIfOnlyHolder(): Promise<boolean> {
    if (!this.isRunning || this.activeRequests > 1 || this.inFlight !== null || this.ensuring !== null) return false
    try {
      await this.unloadModel()
      return true
    } catch {
      return false
    }
  }

  /**
   * Unloads the model when no request at all uses it and none is loading: for a local generation, or by hand
   * from the title bar. Unlike `unloadIfOnlyHolder` it never counts one request as the caller's own, so an answer being
   * written is never cut. Resolves to whether it unloaded.
   */
  async unloadIfIdle(): Promise<boolean> {
    if (!this.isRunning || this.activeRequests > 0 || this.inFlight !== null || this.ensuring !== null) return false
    try {
      await this.unloadModel()
      return true
    } catch {
      return false
    }
  }

  /** `unloadModel`. */
  async unloadModel(): Promise<void> {
    if (!this.hasServer && this.loadedModelId === null) return
    await this.stopServer()
    this.loadedModelId = null
    this.setState('idle', 'No model loaded.')
  }

  /**
   * Aborts whatever stage is in flight. Idempotent: calling it twice, or when
   * nothing is running, does nothing. The in-flight call performs its own
   * cleanup and settles on `idle`.
   */
  cancel(): void {
    this.controller?.abort(new GenerationCancelledError(`${LOCAL_ENHANCER_LABEL} cancelled`))
  }

  /**
   * Ends the llama-server of a run of the app that is gone (`local-enhancer-server.ts`), and removes its launch
   * folder with its key. Called once at launch; the first start waits for it. Only in a real launch: a test's never
   * lists processes, let alone ends one of the user's.
   */
  endLeftovers(): Promise<void> {
    if (this.policy.mode !== 'real') return Promise.resolve()
    this.leftoversSwept = endLlamaLeftovers({
      tempRoot: this.tempRoot,
      currentPid: this.pid,
      listProcesses: this.listProcessesImpl,
      killProcessById: this.killProcessByIdImpl
    }).then(() => undefined)
    return this.leftoversSwept
  }

  /** Called from the quit handler, which waits for it. Kills the server and its children, and removes its key. */
  async dispose(): Promise<void> {
    this.disposals += 1
    this.cancel()
    await this.stopServer()
    this.loadedModelId = null
  }

  /**
   * `_fetchLatestBuild`. Lives here rather
   * than in the renderer because the renderer is not allowed to name a URL.
   */
  async fetchLatestLlamaBuild(): Promise<string> {
    // Not `/releases/latest`: llama.cpp marks its builds as pre-releases, and its
    // latest release (`v1.1.0`) holds no binaries, so the newest build is read from the list.
    const decoded = await this.githubJson('/repos/ggml-org/llama.cpp/releases?per_page=30')
    const tag = pickLatestLlamaCppBuild(releaseListings(decoded))
    if (tag === null) {
      throw new Error('No recent llama.cpp release has a Windows CUDA build.')
    }
    return tag
  }

  /**
   * The archives `build` is installed from for `backend`. A default build's archives are known
   * with the sizes and digests GitHub listed for them (`knownArchives`), so no release is read; for any other tag the
   * release's own asset list is read, names matched exactly, and each archive taken with the size and sha256 that list
   * gives, which the download is then held to. the measurements found a digest on every asset it read; an asset whose list gives none
   * (an older pinned tag) is installed as it was before, held to its `content-length`.
   */
  private async resolveLlamaArchives(
    build: string,
    backend: LlamaCppBackend,
    signal: AbortSignal
  ): Promise<readonly LlamaCppArchive[]> {
    const known = this.knownArchives(build, backend)
    if (known !== null) return known
    if (!LLAMA_CPP_BUILD_TAG.test(build)) {
      throw new Error(`"${build}" is not a llama.cpp build tag (b followed by digits).`)
    }
    const decoded = await this.githubJson(
      `/repos/ggml-org/llama.cpp/releases/tags/${encodeURIComponent(build)}`,
      signal
    )
    const [release] = releaseListings([decoded])
    const archives = pickLlamaCppArchives(build, backend, release?.assets ?? [])
    if (archives === null) throw new Error(LOCAL_ENHANCER_LAUNCH_SENTENCES.noBackendBuild(build, backend))
    return archives
  }

  /** One GitHub API read, by path, decoded. */
  private async githubJson(path: string, signal?: AbortSignal): Promise<unknown> {
    this.assertNetwork()
    const url = `${this.endpoints.githubApi}${path}`
    assertAllowedDownloadUrl(url, this.downloadOrigins)
    const response = await withTimeout(
      this.fetchImpl(url, {
        headers: { Accept: 'application/vnd.github+json', 'User-Agent': USER_AGENT },
        ...(signal === undefined ? {} : { signal })
      }),
      LATEST_BUILD_TIMEOUT_MS
    )
    const body = await response.text()
    if (response.status !== 200) {
      throw new Error(`GitHub API error ${response.status}`)
    }
    try {
      return JSON.parse(body) as unknown
    } catch {
      throw new Error('GitHub API returned a response that is not JSON.')
    }
  }

  // ── Exclusivity ───────────────────────────────────────────

  /**
   * One preparation at a time. The Dart's `loadModel` calls `unloadModel`
   * first, so a second concurrent call kills the server the first call is still
   * waiting on and both end up wrong. Rejecting is the honest answer; the
   * caller cancels and retries.
   */
  private async exclusive(fn: (signal: AbortSignal) => Promise<void>): Promise<void> {
    if (this.inFlight !== null) {
      throw new Error(`${LOCAL_ENHANCER_LABEL} is already preparing. Cancel it before starting again.`)
    }
    const controller = new AbortController()
    this.controller = controller
    const run = fn(controller.signal)
    this.inFlight = run
    try {
      await run
    } finally {
      this.inFlight = null
      if (this.controller === controller) this.controller = null
    }
  }

  /** Cancellation settles on `idle`; anything else is an error state. */
  private failOrCancel(error: unknown, format: (message: string) => string): never {
    if (isCancel(error)) {
      this.progress = null
      this.setState('idle', 'Cancelled.')
      throw error instanceof Error ? error : new GenerationCancelledError()
    }
    this.setState('error', format(errorText(error)))
    throw error
  }

  // ── llama.cpp runtime install ─────────────────────────────

  /** `_ensureLlamaCppRuntime`. */
  private async installLlamaCpp(signal: AbortSignal): Promise<string> {
    const envPath = this.resolveEnvLlamaServer()
    if (envPath !== null) {
      this.emit(`Using llama-server from environment: ${envPath}`)
      return envPath
    }
    // A test data root with no fake origin installs nothing and reads nothing installed.
    if (this.policy.mode === 'off') throw new Error(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)

    signal.throwIfAborted()
    const llamaRoot = this.llamaRoot
    const marker = join(llamaRoot, LLAMA_BUILD_MARKER)
    const staging = `${llamaRoot}${LLAMA_STAGING_SUFFIX}`
    const retired = `${llamaRoot}${LLAMA_RETIRED_SUFFIX}`
    const downloads = `${llamaRoot}${LLAMA_DOWNLOADS_SUFFIX}`
    // A swap a crash cut between its two moves left the installed build aside: put it back.
    if (!existsSync(llamaRoot) && existsSync(retired)) {
      this.assertMayWrite(llamaRoot)
      await rename(retired, llamaRoot).catch(() => undefined)
    }
    const existing = await findLlamaServer(llamaRoot)
    if (existing !== null && (await markerMatches(marker, this.llamaBuild, this.llamaBackend, this.llamaBackendOverride !== null))) {
      this.emit('llama.cpp runtime is ready.')
      return existing
    }
    // Under a fake origin, only into the test's own folder; before the first write (the leftovers' removal).
    this.assertMayWrite(llamaRoot)
    this.assertNetwork()

    // A directory whose marker names another build, or that holds no server at all, is
    // replaced. The Dart deleted it wholesale before downloading (`:266`), so a failed or
    // cancelled download left no runtime at all; the new build is assembled beside it and
    // swapped in only once it is complete.
    const build = this.llamaBuild
    const backend = this.llamaBackend
    await rm(staging, { recursive: true, force: true })
    await rm(retired, { recursive: true, force: true })
    await mkdir(staging, { recursive: true })

    try {
      this.emit(`Installing llama.cpp runtime (${build}, ${LLAMA_CPP_BACKEND_LABELS[backend]})…`)
      const archives = await this.resolveLlamaArchives(build, backend, signal)
      await this.removeOtherArchives(downloads, archives)
      // The bytes of every archive, those kept from an install that was stopped counted from the start.
      const here: number[] = []
      for (const archive of archives) here.push(await this.archiveBytesHere(downloads, archive))
      const note = (state: LocalEnhancerInstallProgress['state']): void =>
        this.noteInstall({ receivedBytes: here.reduce((sum, bytes) => sum + bytes, 0), state })
      note('active')
      // The server archive first; CUDA's runtime archive after it (Vulkan and CPU have none).
      for (const [index, archive] of archives.entries()) {
        const last = index === archives.length - 1
        await this.downloadAndExtract(
          index === 0 ? 'llama.cpp server' : 'CUDA runtime',
          `${this.endpoints.llamaReleases}/${build}/${archive.name}`,
          archive,
          downloads,
          staging,
          signal,
          (state, bytes) => {
            if (bytes !== null) here[index] = bytes
            note(last ? state : 'active')
          }
        )
      }
      if ((await findLlamaServer(staging)) === null) {
        throw new Error('llama-server not found after extracting llama.cpp.')
      }
      await writeFile(join(staging, LLAMA_BUILD_MARKER), llamaCppMarkerText(build, backend))
      signal.throwIfAborted()
      await swapInDirectory(staging, llamaRoot, retired)
      // Kept until now: an install that is stopped or fails takes them again instead of downloading them again.
      await rm(downloads, { recursive: true, force: true }).catch(() => undefined)
    } finally {
      this.installReading = null
      await rm(staging, { recursive: true, force: true })
    }

    const installed = await findLlamaServer(llamaRoot)
    if (installed === null) {
      throw new Error('llama-server not found after extracting llama.cpp.')
    }
    this.emit('llama.cpp runtime is ready.')
    return installed
  }

  /**
   * `_resolveEnvLlamaServer`. A real launch's only: a test
   * launch inherits the developer's environment, and would otherwise start their llama-server.
   */
  private resolveEnvLlamaServer(): string | null {
    if (!localEnhancerHonoursDeveloperServer(this.policy)) return null
    const raw = LLAMA_SERVER_ENV_KEYS.map((key) => this.env[key] ?? '')
      .find((value) => value.trim().length > 0)
      ?.trim()
    if (raw === undefined || raw.length === 0) return null
    if (existsSync(raw) && statSync(raw).isFile()) return raw
    if (!existsSync(raw)) return null
    return findLlamaServerSync(raw)
  }

  /** `_downloadAndExtractRuntimeZip`. */
  private async downloadAndExtract(
    label: string,
    url: string,
    archive: LlamaCppArchive,
    downloads: string,
    targetDir: string,
    signal: AbortSignal,
    note: (state: LocalEnhancerInstallProgress['state'], bytes: number | null) => void
  ): Promise<void> {
    await mkdir(downloads, { recursive: true })
    const archivePath = join(downloads, archive.name)
    // Held to the size and sha256 its release lists, where it lists them.
    const expected: ExpectedDownload | undefined =
      archive.size !== null && archive.sha256 !== null
        ? { size: archive.size, sha256: archive.sha256, source: 'release' }
        : undefined
    if (expected === undefined || !(await this.archiveKept(label, archivePath, expected, signal, note))) {
      await this.downloadFile(label, url, archivePath, signal, expected, {
        ...this.statusSink(),
        bytes: (received) => note('active', received),
        checking: () => note('checking', null)
      })
    }

    this.emit(`Extracting ${label}…`)
    note('installing', null)
    try {
      await this.extractZipImpl(archivePath, targetDir, signal)
    } finally {
      // One its release lists no sha256 for could not be checked again, so nothing would ever read it: deleted whether
      // or not the extraction worked, or a failed one strands several hundred megabytes for good. The others are kept
      // until the install is over, and the next install removes those of another build.
      if (expected === undefined) await rm(archivePath, { force: true })
    }
  }

  /** Whether a whole archive is here from an install that was stopped: checked again, and removed when it is another file. */
  private async archiveKept(
    label: string,
    archivePath: string,
    expected: ExpectedDownload,
    signal: AbortSignal,
    note: (state: LocalEnhancerInstallProgress['state'], bytes: number | null) => void
  ): Promise<boolean> {
    if ((await fileSize(archivePath)) !== expected.size) return false
    this.emit(`Checking ${label}…`)
    note('checking', expected.size)
    if ((await this.hashFileImpl(archivePath, signal)).toLowerCase() === expected.sha256.toLowerCase()) return true
    await rm(archivePath, { force: true })
    return false
  }

  /** The bytes of an archive here already: whole, or an unfinished part that will be resumed. */
  private async archiveBytesHere(downloads: string, archive: LlamaCppArchive): Promise<number> {
    if (archive.size === null || archive.sha256 === null) return 0
    const path = join(downloads, archive.name)
    if ((await fileSize(path)) === archive.size) return archive.size
    const part = await fileSize(`${path}.part`)
    return part > archive.size ? 0 : part
  }

  /**
   * Removes the archives nothing reads any more: those a stopped install of another build or backend left, and
   * every one in the work folder, where they went before they had a folder of their own.
   */
  private async removeOtherArchives(downloads: string, archives: readonly LlamaCppArchive[]): Promise<void> {
    const mine = new Set(archives.flatMap((archive) => [archive.name, `${archive.name}.part`]))
    const remove = async (folder: string, gone: (name: string) => boolean): Promise<void> => {
      for (const name of (await readdir(folder).catch(() => [])).filter(gone)) {
        await rm(join(folder, name), { force: true }).catch(() => undefined)
      }
    }
    await remove(downloads, (name) => !mine.has(name))
    await remove(this.workDir, (name) => LLAMA_ARCHIVE_NAME.test(name))
  }

  // ── Model assets ──────────────────────────────────────────

  /** Where a download reports by default: the runtime's own status line, as the dialogs' downloads always did. */
  private statusSink(): DownloadSink {
    return { emit: (message, progress) => this.emit(message, progress) }
  }

  /** The book of the catalogue in use, as the runtime reads it (the model list's queue asks it). */
  modelBook(): LocalEnhancerModelBook {
    return this.models()
  }

  /**
   * The book that names `modelId`'s files: the records of what was chosen on Hugging Face for an own id, else
   * the catalogue in use. A file of the user's own is in neither, so nothing here downloads or deletes it.
   */
  bookOf(modelId: string): LocalEnhancerModelBook {
    return isLocalEnhancerOwnFileId(modelId) && this.hub !== null ? this.hub.book : this.models()
  }

  /**
   * The llama.cpp build `modelId` needs when the one in use is older, else null (the check, which the model
   * list shows too). The developer's own llama-server names no build, so it is not held to one.
   */
  newerBuildNeeded(modelId: string): string | null {
    const minBuild = this.models().model(modelId)?.minBuild ?? null
    if (minBuild === null || this.resolveEnvLlamaServer() !== null) return null
    return llamaCppBuildOlderThan(this.llamaBuild, minBuild) ? minBuild : null
  }

  /** Whether a load or the llama.cpp install is under way (the model list's queue waits for it). */
  get preparing(): boolean {
    return this.inFlight !== null
  }

  /** Resolves once no load or install is under way, and no server is still stopping. */
  async whenIdle(): Promise<void> {
    while (this.inFlight !== null || this.exiting !== null) {
      await this.inFlight?.catch(() => undefined)
      await this.exiting?.catch(() => undefined)
    }
  }

  /** The model the model list is downloading now, or null. */
  get listDownloading(): string | null {
    return this.listDownloadId
  }

  /**
   * Whether `modelId` is loaded, being loaded, or serving: the model list's Delete is refused then, and
   * a request that is still using it keeps it.
   */
  holdsModel(modelId: string): boolean {
    if (this.loadingModelId === modelId) return true
    return this.loadedModelId === modelId && (this.hasServer || this.activeRequests > 0)
  }

  /**
   * One model's files as they are on disk, by the one rule a load reads (`fileOnDisk`): how many it
   * names and how many are here, the bytes here (complete files and parts), and what a download still has to fetch.
   * A test data root with no fake origin reads nothing, as the downloads do there.
   */
  modelDiskState(modelId: string): LocalEnhancerModelDiskState {
    const files = this.bookOf(modelId).files(modelId)
    let present = 0
    let bytesOnDisk = 0
    let missingBytes = 0
    for (const file of files) {
      const path = join(this.modelsRoot, file.folder, file.name)
      if (this.policy.mode !== 'off' && this.fileOnDisk(file)) {
        present += 1
        bytesOnDisk += statSizeOf(path)
        continue
      }
      const part = this.policy.mode === 'off' ? 0 : statSizeOf(`${path}.part`)
      const size = file.pin?.size ?? 0
      bytesOnDisk += part
      missingBytes += Math.max(0, size - (part > size ? 0 : part))
    }
    return { files: files.length, present, bytesOnDisk, missingBytes }
  }

  /** The free space of the drive the models are stored on, or null when it does not answer. */
  async modelsDriveFree(): Promise<number | null> {
    if (this.policy.mode === 'off') return null
    const space = await this.driveSpaceImpl(this.modelsRoot).catch(() => null)
    return space?.free ?? null
  }

  /**
   * Downloads every file `modelId` still lacks, as a load would, and loads nothing. Only the model list's
   * queue calls it, after `whenIdle`, so one `.part` never has two writers: while it runs, a load that would fetch a
   * file is refused (`loadModel`). It reports through `sink`, never the runtime's status line, so a model that is
   * loaded meanwhile keeps saying so, and Chat keeps using it.
   */
  async downloadModel(modelId: string, signal: AbortSignal, sink: DownloadSink): Promise<void> {
    const book = this.bookOf(modelId)
    if (book.files(modelId).length === 0) throw new Error(LOCAL_ENHANCER_UNLISTED_MODEL)
    if (this.policy.mode === 'off') throw new Error(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
    if (this.inFlight !== null || this.listDownloadId !== null) {
      throw new Error(`${LOCAL_ENHANCER_LABEL} is already preparing. Cancel it before starting again.`)
    }
    this.listDownloadId = modelId
    try {
      // Never a byte into a folder with no record: the app could then neither list nor delete it.
      if (isLocalEnhancerOwnFileId(modelId)) await this.hub?.keep(modelId)
      await this.downloadModelFiles(modelId, book, signal, sink)
    } finally {
      this.listDownloadId = null
    }
  }

  /**
   * Removes the app's own files of `modelId` from its folder under the model root, and their parts, and
   * the folder when that leaves it empty. Never a file another model of the catalogue in use also names, never a file
   * or folder reached through a link or outside the model root, never one the model list did not name (a file the
   * user put beside them stays). Refused while the model is held (`holdsModel`) or the list downloads it, and while it
   * runs no load of that model starts (`deletingModelId`). Resolves to the files and bytes removed.
   */
  async deleteModelFiles(modelId: string): Promise<{ readonly files: number; readonly bytes: number }> {
    const book = this.bookOf(modelId)
    const model = book.model(modelId)
    if (model === null || book.files(modelId).length === 0) throw new Error(LOCAL_ENHANCER_UNLISTED_MODEL)
    if (this.policy.mode === 'off') throw new Error(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
    if (this.holdsModel(modelId)) {
      throw new Error(LOCAL_ENHANCER_DELETE_SENTENCES.inUse(model.label))
    }
    if (this.listDownloadId === modelId) throw new Error(LOCAL_ENHANCER_DELETE_SENTENCES.downloading(model.label))
    const root = this.modelsRoot
    this.assertMayWrite(root)
    // Marked before the first await: no load of it starts (`loadModel`, `ensureServerReady`) until it is done.
    this.deletingModelId = modelId
    try {
      const removed = await this.removeModelFiles(modelId, model.label, book, root)
      // The record goes last, so a Delete that stopped halfway can be asked again.
      if (isLocalEnhancerOwnFileId(modelId)) await this.hub?.forget(modelId)
      return removed
    } finally {
      this.deletingModelId = null
    }
  }

  private async removeModelFiles(
    modelId: string,
    label: string,
    book: LocalEnhancerModelBook,
    root: string
  ): Promise<{ readonly files: number; readonly bytes: number }> {
    // A file another model also needs stays (the catalogue gives each model a folder of its own, so today none does).
    const shared = new Set<string>()
    for (const other of book.ids) {
      if (other === modelId) continue
      for (const file of book.files(other)) shared.add(`${file.folder}/${file.name}`.toLowerCase())
    }
    let realRoot: string
    try {
      realRoot = await realpath(root)
    } catch {
      // A drive that went away holds the files still, so its model is not said to be deleted.
      if (isLocalEnhancerOwnFileId(modelId)) throw new Error(LOCAL_ENHANCER_DELETE_SENTENCES.noFolder)
      return { files: 0, bytes: 0 }
    }
    const targets: string[] = []
    const folders = new Set<string>()
    for (const file of book.files(modelId)) {
      if (shared.has(`${file.folder}/${file.name}`.toLowerCase())) continue
      const folder = join(root, file.folder)
      folders.add(folder)
      for (const path of [join(folder, file.name), `${join(folder, file.name)}.part`]) {
        const info = await lstat(path).catch(() => null)
        if (info === null) continue
        // Never through a link, and never a file whose real place is not inside the model root.
        if (info.isSymbolicLink() || !info.isFile()) throw new Error(LOCAL_ENHANCER_DELETE_SENTENCES.outside)
        const real = await realpath(path).catch(() => null)
        if (real === null || !isInside(realRoot, real)) throw new Error(LOCAL_ENHANCER_DELETE_SENTENCES.outside)
        targets.push(path)
      }
    }
    for (const folder of folders) {
      const info = await lstat(folder).catch(() => null)
      if (info !== null && info.isSymbolicLink()) throw new Error(LOCAL_ENHANCER_DELETE_SENTENCES.outside)
    }
    let files = 0
    let bytes = 0
    for (const path of targets) {
      const size = statSizeOf(path)
      try {
        await rm(path)
      } catch {
        throw new Error(LOCAL_ENHANCER_DELETE_SENTENCES.locked(label))
      }
      files += 1
      bytes += size
    }
    for (const folder of folders) {
      // Only when nothing is left in it: a file the user put there keeps its folder.
      await rmdir(folder).catch(() => undefined)
    }
    return { files, bytes }
  }

  /**
   * `_downloadAssets`, for any entry of the catalogue in use. A
   * file already on disk (`fileOnDisk`) is kept as it is. Every other file is fetched from its pinned revision
   * (`huggingFaceFileUrl`, never `resolve/main`) and held to its pinned size and sha256 before its `.part` is renamed.
   * Before the first byte: the entry must still be downloadable, the app must know its pins, and the drive must have
   * room for what is still missing plus a margin. Only the install and download dialogs reach this (`loadModel`):
   * a request never does.
   */
  private async downloadModelFiles(
    modelId: string,
    book: LocalEnhancerModelBook,
    signal: AbortSignal,
    sink: DownloadSink = this.statusSink()
  ): Promise<void> {
    const modelsRoot = this.modelsRoot
    const files = book.files(modelId)
    const name = book.model(modelId)?.label ?? modelId
    const missing = files.filter((file) => !this.fileOnDisk(file))
    if (missing.length > 0) {
      // A file still to fetch is written only where this launch may write, asked before the first folder.
      this.assertMayWrite(modelsRoot)
      this.assertNetwork()
      if (book.model(modelId)?.downloadable === false) throw new Error(LOCAL_ENHANCER_DOWNLOAD_SENTENCES.notDownloadable(name))
      if (missing.some((file) => file.pin === null)) throw new Error(LOCAL_ENHANCER_DOWNLOAD_SENTENCES.noPins(name))
      await this.checkRoom(name, missing, signal)
    }
    await mkdir(modelsRoot, { recursive: true })

    let completed = 0
    const total = files.length
    let checked: string | null = null
    // The bytes of the entry already here, then of each file as it arrives, for the model list.
    let doneBytes = 0

    for (const file of files) {
      signal.throwIfAborted()
      const targetDir = join(modelsRoot, file.folder)
      if (checked !== file.folder) {
        checked = file.folder
        await mkdir(targetDir, { recursive: true })
        sink.emit(`Checking ${file.folder}…`)
      }
      const targetFile = join(targetDir, file.name)
      if (this.fileOnDisk(file)) {
        doneBytes += file.pin?.size ?? 0
        sink.bytes?.(doneBytes)
        completed++
        sink.emit(`Already present: ${file.name} (${completed}/${total})`, (completed * 100) / total)
        continue
      }
      // Checked above: a file still missing has its pin.
      const pin = file.pin
      if (pin === null) throw new Error(LOCAL_ENHANCER_DOWNLOAD_SENTENCES.noPins(name))
      sink.emit(`Downloading ${file.name} from ${pin.repository}…`)
      await this.downloadFile(
        file.name,
        huggingFaceFileUrl(this.endpoints.huggingFace, pin),
        targetFile,
        signal,
        { size: pin.size, sha256: pin.sha256, source: isLocalEnhancerOwnFileId(modelId) ? 'hub' : 'catalog' },
        {
          ...sink,
          bytes: (received: number) => sink.bytes?.(doneBytes + received)
        }
      )
      doneBytes += pin.size
      sink.bytes?.(doneBytes)
      completed++
      sink.emit(`Downloaded: ${file.name} (${completed}/${total})`, (completed * 100) / total)
    }
  }

  /**
   * Fails a model download, before anything is fetched, when the drive lacks room for what it still needs (each
   * missing file's pinned size less the part already here) plus the margin: sd.cpp's rule. A drive that
   * does not answer counts as having room, as sd.cpp's own check does.
   */
  private async checkRoom(name: string, missing: readonly LocalEnhancerModelFile[], signal: AbortSignal): Promise<void> {
    let needed = 0
    for (const file of missing) {
      if (file.pin === null) continue
      const part = await fileSize(`${join(this.modelsRoot, file.folder, file.name)}.part`)
      needed += Math.max(0, file.pin.size - (part > file.pin.size ? 0 : part))
    }
    if (needed === 0) return
    const space = await this.driveSpaceImpl(this.modelsRoot).catch(() => null)
    signal.throwIfAborted()
    if (space === null || space.free >= needed + LOCAL_ENHANCER_DOWNLOAD_ROOM_MARGIN_BYTES) return
    throw new Error(LOCAL_ENHANCER_DOWNLOAD_SENTENCES.noRoom(name, needed, space.free))
  }

  // ── Downloads ─────────────────────────────────────────────

  /**
   * `_downloadHuggingFaceFile`, with the
   * three things it lacks: a resumable `.part`, a size check against
   * `content-length`, and retries.
   *
   * A model file is also held to its pinned size and sha256 (`expected`) before the rename: a part
   * that does not match is removed and the download fails in the app's words (a wrong hash is not retried). The
   * llama.cpp archives pass none, and are checked as before.
   */
  private async downloadFile(
    label: string,
    url: string,
    targetFile: string,
    signal: AbortSignal,
    expected?: ExpectedDownload,
    sink: DownloadSink = this.statusSink()
  ): Promise<void> {
    this.assertNetwork()
    this.assertMayWrite(targetFile)
    assertAllowedDownloadUrl(url, this.downloadOrigins)
    await mkdir(dirname(targetFile), { recursive: true })
    const partFile = `${targetFile}.part`

    for (let attempt = 1; ; attempt++) {
      signal.throwIfAborted()
      let resumeFrom = await fileSize(partFile)
      try {
        if (expected !== undefined && resumeFrom > expected.size) {
          // Longer than the file can be: never resumed into.
          await rm(partFile, { force: true })
          resumeFrom = 0
        }
        if (expected === undefined || resumeFrom < expected.size) {
          await this.fetchToPart(label, url, partFile, resumeFrom, signal, sink, expected)
        }
        if (expected !== undefined) await this.checkPart(label, partFile, expected, signal, sink)
        break
      } catch (error) {
        if (isCancel(error) || signal.aborted) throw error
        if (error instanceof WrongFileError) {
          await rm(partFile, { force: true })
          throw error
        }
        if (error instanceof RefusedFileError) throw error
        if (attempt >= this.downloadAttempts) throw error
        // Why, only in the app's own words: the system's or the network's name a folder or an address.
        const reason = localEnhancerDownloadFailure(error)
        sink.emit(
          `Retrying ${label} (attempt ${attempt + 1} of ${this.downloadAttempts})…` +
            (reason === errorText(error) ? ` ${reason}` : '')
        )
      }
    }

    await rm(targetFile, { force: true })
    await rename(partFile, targetFile)
  }

  /** Holds a finished part to its pinned size, then its sha256; a part that does not match is removed. */
  private async checkPart(
    label: string,
    partFile: string,
    expected: ExpectedDownload,
    signal: AbortSignal,
    sink: DownloadSink
  ): Promise<void> {
    const size = await fileSize(partFile)
    if (size !== expected.size) {
      await rm(partFile, { force: true })
      throw new Error(wrongSizeSentence(label, size, expected))
    }
    sink.emit(`Checking ${label}…`)
    sink.checking?.(label)
    const sha256 = (await this.hashFileImpl(partFile, signal)).toLowerCase()
    if (sha256 !== expected.sha256.toLowerCase()) {
      await rm(partFile, { force: true })
      throw new WrongFileError(wrongHashSentence(label, expected))
    }
  }

  private async fetchToPart(
    label: string,
    url: string,
    partFile: string,
    resumeFrom: number,
    signal: AbortSignal,
    out: DownloadSink,
    expected?: ExpectedDownload
  ): Promise<void> {
    const headers: Record<string, string> = { 'User-Agent': USER_AGENT }
    if (resumeFrom > 0) headers['Range'] = `bytes=${resumeFrom}-`

    const response = await this.fetchImpl(url, { headers, signal })

    let offset = resumeFrom
    if (resumeFrom > 0 && response.status === 206) {
      out.emit(`Resuming ${label} at ${resumeFrom} bytes…`)
    } else if (response.status === 200) {
      // The server ignored the range, or there was nothing to resume: start
      // over rather than appending a second copy of the file to the first.
      if (resumeFrom > 0) out.emit(`${label} cannot be resumed; restarting.`)
      offset = 0
    } else {
      // The status alone. The body is a server's page of any length, and this line reaches the window.
      await response.body?.cancel().catch(() => undefined)
      const problem = `Failed to download ${label} (${response.status}).`
      throw [401, 403, 404].includes(response.status) ? new RefusedFileError(problem) : new Error(problem)
    }
    if (response.body === null) {
      throw new Error(`Failed to download ${label}: the response had no body.`)
    }

    const header = response.headers.get('content-length')
    const remaining = header === null ? 0 : Number.parseInt(header, 10)
    const total = Number.isFinite(remaining) && remaining > 0 ? offset + remaining : 0
    let received = offset
    let lastBucket = offset > 0 && total > 0 ? Math.floor((offset * 10) / total) : -1

    const sink = createWriteStream(partFile, { flags: offset > 0 ? 'a' : 'w' })
    const reader: ReadableStreamDefaultReader<Uint8Array> = response.body.getReader()
    out.bytes?.(received)
    const report = (bytes: number): void => {
      received += bytes
      out.bytes?.(received)
      if (total <= 0) return
      const bucket = Math.floor((received * 10) / total)
      if (bucket <= lastBucket) return
      lastBucket = bucket
      const percent = Math.min(100, Math.max(0, (received * 100) / total))
      out.emit(`Downloading ${label}: ${percent.toFixed(0)}%`, percent)
    }

    // Chunk-by-chunk rather than `Readable.fromWeb`: the web-stream types differ
    // between the node and DOM lib sets this repo compiles against, and reading
    // explicitly is what lets progress be computed from bytes that actually
    // arrived rather than from a timer.
    const source = Readable.from(
      (async function* (): AsyncGenerator<Uint8Array> {
        try {
          for (;;) {
            signal.throwIfAborted()
            const { done, value } = await reader.read()
            if (done) return
            // More than the file can be is never written on: it is another file.
            if (expected !== undefined && received + value.length > expected.size) {
              void reader.cancel().catch(() => undefined)
              throw new WrongFileError(wrongSizeSentence(label, received + value.length, expected))
            }
            report(value.length)
            yield value
          }
        } finally {
          reader.releaseLock()
        }
      })()
    )
    await pipeline(source, sink)

    if (total > 0 && received !== total) {
      // A short body renamed over the target would be indistinguishable from a
      // complete download forever after, because the "already present" check
      // only asks whether the file is non-empty. Discard it instead.
      await rm(partFile, { force: true })
      throw new Error(
        `Download of ${label} ended at ${received} bytes, expected ${total}.`
      )
    }
  }

  // ── Subprocess ────────────────────────────────────────────

  /** `_LlamaCppRuntime._startServer`. */
  private async startServer(
    modelId: string,
    spec: LocalEnhancerRuntimeSpec,
    llamaServerPath: string,
    signal: AbortSignal
  ): Promise<void> {
    const assetsDir = join(this.modelsRoot, spec.assetsFolder)
    await this.launchServer(
      {
        name: spec.displayName,
        logTag: modelId,
        modelPath: join(assetsDir, spec.modelFile),
        projectorPath: spec.mmprojFile === null ? null : join(assetsDir, spec.mmprojFile),
        chatTemplatePath: spec.chatTemplateFile === null ? null : join(assetsDir, spec.chatTemplateFile),
        contextLength: spec.contextLength
      },
      llamaServerPath,
      signal
    )
  }

  /** Starts llama-server on `plan` (a catalogue entry's or an own file's) and waits until it answers. */
  private async launchServer(plan: ServerPlan, llamaServerPath: string, signal: AbortSignal): Promise<void> {
    await this.stopServer()
    signal.throwIfAborted()
    // Never a process under a test data root; under a fake origin, that origin's port.
    if (this.policy.mode === 'off') throw new Error(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
    const fakeOrigin = this.policy.mode === 'fake' ? this.policy.origin : null
    // A server a crashed run left holds the graphics card's memory: it is ended before another starts.
    await untilAborted(this.leftoversSwept, signal)
    const port = fakeOrigin !== null ? originPort(fakeOrigin) : await this.findFreePortImpl()
    signal.throwIfAborted()

    const args = ['-m', plan.modelPath]
    // `args.insertAll(2, ['--mmproj', …])` (`:772`) — the mmproj pair sits
    // between the model and the host, which is the order llama-server logs.
    if (plan.projectorPath !== null) args.push('--mmproj', plan.projectorPath)
    // No GPU layer count. llama-server's `--fit` (on by default) then places as many layers on the card
    // as its free memory holds, and the rest in RAM, where a forced count made it abort its fit and push other
    // programs off the card. `-c` stays the entry's, so the window the agent knows stays true.
    args.push('--host', SERVER_HOST, '--port', String(port), '-c', String(plan.contextLength))
    // The launch's own key, in a file beside nothing else, so no web page can use the model. The name is
    // relative to the launch folder, which is the server's working folder: llama-server opens it with the C runtime's
    // narrow path, which a temp folder with letters outside the system's code page would not survive.
    args.push('--api-key-file', LLAMA_KEY_FILE)
    if (plan.chatTemplatePath !== null) {
      args.push('--jinja', '--chat-template-file', plan.chatTemplatePath)
    }

    const server: LocalEnhancerServer = {
      baseUrl: fakeOrigin ?? `http://${SERVER_HOST}:${port}`,
      apiKey: this.randomKey()
    }
    if (fakeOrigin !== null) {
      await this.startFakeServer(server, plan.name, args, signal)
      return
    }

    await mkdir(this.workDir, { recursive: true })
    const folder = await makeLlamaLaunchFolder(this.tempRoot, server.apiKey)
    let child: ChildProcess
    try {
      // The last look before a process exists: a cancel or the quit may have come while the folder was made.
      signal.throwIfAborted()
      this.openLog(plan.logTag)
      this.emit(`Starting llama-server on port ${port}…`)
      child = this.spawnImpl(llamaServerPath, args, folder)
    } catch (error) {
      this.closeLog()
      await removeLlamaLaunchFolder(folder)
      throw error
    }
    this.child = child
    this.currentServer = server
    // The folder goes with the process, however it ends (a stop, a crash, a failed start). It is the process's
    // working folder, which Windows does not let go of before.
    this.launchCleared = waitForExit(child).then(() => removeLlamaLaunchFolder(folder))

    const exit: { done: boolean; code: number | null } = { done: false, code: null }
    child.once('error', (cause: Error) => {
      exit.done = true
      this.emit(`llama-server could not be started: ${cause.message}`)
    })
    child.once('exit', (code) => {
      exit.done = true
      exit.code = code
      if (this.child !== child) return
      // The supervised case: the server died on its own. Surfaced as an error
      // rather than leaving a UI waiting on a base URL that answers nothing.
      this.child = null
      this.currentServer = null
      this.loadedModelId = null
      this.closeLog()
      if (this.state === 'running') {
        this.setState('error', `llama-server exited unexpectedly (code ${String(code)}).`)
      }
    })
    child.stdout?.on('data', (chunk: Buffer) => this.logStream?.write(chunk))
    child.stderr?.on('data', (chunk: Buffer) => this.logStream?.write(chunk))
    if (child.pid !== undefined) {
      // Best effort: with no note, a server that outlived a crash is only not found again.
      await writeServerLaunchNote(folder, {
        app: this.pid,
        appExe: this.execPath,
        server: child.pid,
        exe: llamaServerPath
      }).catch(() => undefined)
    }

    await this.waitUntilReady(
      server,
      plan.name,
      () => {
        if (this.child !== child && !exit.done) {
          throw new Error('llama-server was replaced while starting.')
        }
        if (exit.done) {
          // The app's sentence, naming the model; llama-server's own words stay in its log.
          throw new ServerExitedWhileStarting(LOCAL_ENHANCER_LAUNCH_SENTENCES.exitedWhileStarting(plan.name, exit.code))
        }
      },
      signal
    )
  }

  /**
   * The start under a test's fake origin. No process: the launch the app would have made (its build
   * and argument vector) is told to the fake (`LLAMA_FAKE_LAUNCH_PATH`), which may refuse it as a server that exits
   * while starting, and the fake is then waited for exactly as a started server is. No key file is written; the
   * key is told beside the vector, as the file's content, and the fake then answers nothing without it.
   */
  private async startFakeServer(
    server: LocalEnhancerServer,
    name: string,
    args: readonly string[],
    signal: AbortSignal
  ): Promise<void> {
    const origin = server.baseUrl
    this.emit(`Starting llama-server on port ${originPort(origin)}…`)
    const response = await withTimeout(
      this.fetchImpl(`${origin}${LLAMA_FAKE_LAUNCH_PATH}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ build: this.llamaBuild, backend: this.llamaBackend, args, apiKey: server.apiKey }),
        signal
      }),
      READY_PROBE_TIMEOUT_MS
    )
    const answer = await response.text().catch(() => '')
    if (response.status !== 200) {
      throw new ServerExitedWhileStarting(LOCAL_ENHANCER_LAUNCH_SENTENCES.exitedWhileStarting(name, fakeExitCode(answer)))
    }
    this.fakeServing = true
    this.currentServer = server
    await this.waitUntilReady(
      server,
      name,
      () => {
        if (!this.fakeServing) throw new Error('llama-server was replaced while starting.')
      },
      signal
    )
  }

  /**
   * `_LlamaCppRuntime.ensureServerReady`: `GET <server>/v1/models` until it
   * answers 200. `stillStarting` throws when the server went away or was replaced meanwhile. A 401 is no
   * server still loading (that is a 503): something else answers on this port, and waiting would not change it.
   */
  private async waitUntilReady(
    server: LocalEnhancerServer,
    name: string,
    stillStarting: () => void,
    signal: AbortSignal
  ): Promise<void> {
    const deadline = this.now() + this.readyTimeoutMs
    let lastError = ''
    let refused = false

    while (this.now() < deadline) {
      signal.throwIfAborted()
      stillStarting()
      try {
        const response = await withTimeout(
          this.fetchImpl(`${server.baseUrl}/v1/models`, { headers: localEnhancerAuthHeaders(server), signal }),
          READY_PROBE_TIMEOUT_MS
        )
        if (response.status === 200) {
          this.emit('Local inference server is ready.')
          return
        }
        lastError = `HTTP ${response.status}`
        refused = response.status === 401
      } catch (error) {
        if (signal.aborted) throw error
        lastError = errorText(error)
      }
      if (refused) throw new Error(LOCAL_ENHANCER_LAUNCH_SENTENCES.keyRefused(name))
      await sleep(this.readyPollIntervalMs, signal)
    }
    throw new Error(`Timed out waiting for llama-server. ${lastError}`)
  }

  /** `_LlamaCppRuntime.dispose`. */
  private async stopServer(): Promise<void> {
    const child = this.child
    this.child = null
    this.currentServer = null
    if (this.fakeServing) {
      // The fake is told the server stopped, best effort, so a test can see an unload.
      this.fakeServing = false
      if (this.policy.mode === 'fake') await this.tellFakeStopped(this.policy.origin)
    }
    if (child !== null) {
      try {
        this.killTreeImpl(child)
      } catch {
        // An already-dead process is not an error (`:724`).
      }
      const exit = waitForExit(child)
      this.exiting = exit
      try {
        await exit
      } finally {
        if (this.exiting === exit) this.exiting = null
      }
    } else if (this.exiting !== null) {
      // Another caller is already waiting for the old process to go (an auto-unload still
      // in progress when the next load begins). Wait with it: starting a second server
      // while the first still holds its memory is what an unload exists to prevent.
      await this.exiting
    }
    // And for its launch folder to be gone, with the key in it.
    await this.launchCleared
    this.closeLog()
  }

  /** Best effort: the fake gone already, or slow to answer, is no reason for an unload to fail or wait. */
  private async tellFakeStopped(origin: string): Promise<void> {
    try {
      const response = await withTimeout(
        this.fetchImpl(`${origin}${LLAMA_FAKE_STOP_PATH}`, { method: 'POST' }),
        READY_PROBE_TIMEOUT_MS
      )
      await response.text().catch(() => '')
    } catch {
      // Nothing to undo: the runtime already holds no server.
    }
  }

  // ── Isolation ──────────────────────────────

  /** Throws the policy's sentence when this launch may not read GitHub or Hugging Face (a test data root alone). */
  private assertNetwork(): void {
    const problem = localEnhancerNetworkProblem(this.policy)
    if (problem !== null) throw new Error(problem)
  }

  /** Throws the policy's sentence when this launch may not write `path`. */
  private assertMayWrite(path: string): void {
    const problem = localEnhancerWriteProblem(this.policy, path)
    if (problem !== null) throw new Error(problem)
  }

  private openLog(tag: string): void {
    const logFile = join(this.workDir, `local_enhancer_${tag}_${this.now()}.log`)
    const logStream = createWriteStream(logFile, { flags: 'a' })
    logStream.on('error', (cause: Error) => {
      this.emit(`llama-server log unavailable: ${cause.message}`)
      if (this.logStream === logStream) this.logStream = null
    })
    this.logStream = logStream
  }

  private closeLog(): void {
    this.logStream?.end()
    this.logStream = null
  }

  // ── State helpers ─────────────────────────────────────────

  /** `_setState`. */
  private setState(state: LocalEnhancerState, text: string): void {
    this.state = state
    this.progress = null
    this.statusText = text
    this.onStatus?.(this.status())
  }

  /**
   * `_emit` pushes onto the broadcast
   * `statusEvents` stream, which is what the Flutter dialog renders. The port
   * has one pushed status object rather than a stream plus a separate text, so
   * the detail line lands in `statusText` and the state is left alone.
   */
  private emit(message: string, progress?: number): void {
    console.log(`[LocalEnhancerRuntime] ${message}`)
    this.statusText = message
    this.progress = progress === undefined ? null : Math.min(100, Math.max(0, progress))
    this.onStatus?.(this.status())
  }
}

// ══════════════════════════════════════════════════════════
// Helpers
// ══════════════════════════════════════════════════════════

/** A file's size, or 0 when it is not there. */
function statSizeOf(path: string): number {
  try {
    const info = statSync(path)
    return info.isFile() ? info.size : 0
  } catch {
    return 0
  }
}

/** Whether `path` is `root` or inside it (both real paths; case-insensitive, as Windows paths are). */
function isInside(root: string, path: string): boolean {
  const from = relative(root.toLowerCase(), path.toLowerCase())
  return from.length > 0 && !from.startsWith('..') && !isAbsolute(from)
}

/**
 * `_buildHuggingFaceUri`, at a pinned revision: a catalogue file's
 * address, `<hub>/<repository>/resolve/<revision>/<path>`, every segment encoded, as sd.cpp builds its own. Never
 * `resolve/main`, whose bytes may move under the sha256.
 */
export function huggingFaceFileUrl(
  base: string,
  file: Pick<LocalEnhancerCatalogFile, 'repository' | 'revision' | 'path'>
): string {
  const segments = [
    ...file.repository.split('/').map(encodeURIComponent),
    'resolve',
    encodeURIComponent(file.revision),
    ...file.path.split('/').map(encodeURIComponent)
  ]
  return `${base.replace(/\/+$/, '')}/${segments.join('/')}`
}

/** A file's sha256, lower-case hex, read in 4 MiB chunks and cancellable between them. */
async function sha256File(path: string, signal: AbortSignal): Promise<string> {
  const hash = createHash('sha256')
  for await (const chunk of createReadStream(path, { highWaterMark: 4 * 1024 * 1024 })) {
    signal.throwIfAborted()
    hash.update(chunk as Buffer)
  }
  return hash.digest('hex')
}

/** An `http:` origin's port (the fake's), 80 when it names none. */
function originPort(origin: string): number {
  const port = new URL(origin).port
  return port === '' ? 80 : Number(port)
}

/** The exit code a fake's refused launch names (`{ "code": n }`), else 1. */
function fakeExitCode(answer: string): number {
  try {
    const code = (JSON.parse(answer) as { code?: unknown }).code
    return typeof code === 'number' && Number.isInteger(code) ? code : 1
  } catch {
    return 1
  }
}

function normalizeOverride(value: string | null | undefined): string | null {
  const trimmed = value?.trim() ?? ''
  return trimmed.length === 0 ? null : trimmed
}

/**
 * Puts the complete folder `next` at `target`, keeping whatever was at `target` until it
 * has: the old folder is moved aside to `retired`, the new one moved in, and the old one
 * deleted. When the new one cannot be moved in, the old one is moved back, so a failure
 * never leaves `target` empty. A folder Windows holds open (a server still running from
 * it) refuses the first move, which leaves everything as it was.
 */
export async function swapInDirectory(next: string, target: string, retired: string): Promise<void> {
  const hadTarget = existsSync(target)
  if (hadTarget) {
    try {
      await rename(target, retired)
    } catch {
      throw new FolderInUseError(
        'The installed llama.cpp runtime is in use and could not be replaced. Unload the model and try again.'
      )
    }
  }
  try {
    await rename(next, target)
  } catch (error) {
    if (hadTarget) await rename(retired, target).catch(() => undefined)
    throw error
  }
  if (hadTarget) await rm(retired, { recursive: true, force: true }).catch(() => undefined)
}

/**
 * Whether a marker's text names `build` for `backend` (a marker naming no backend is CUDA's). While no
 * backend is stored (`backendChosen` false), a marker written stands for its build whatever is detected:
 * it is the CUDA build the user already runs, and changing nothing must not install again.
 */
function markerNames(text: string, build: string, backend: LlamaCppBackend, backendChosen: boolean): boolean {
  const marker = parseLlamaCppMarker(text)
  if (marker === null || marker.build !== build) return false
  if (marker.backend === backend) return true
  return !backendChosen && text.trim().split(/\s+/u).length === 1
}

async function markerMatches(
  markerPath: string,
  build: string,
  backend: LlamaCppBackend,
  backendChosen: boolean
): Promise<boolean> {
  try {
    return markerNames(await readFile(markerPath, 'utf8'), build, backend, backendChosen)
  } catch {
    return false
  }
}

/** `_findLlamaServer`. */
export async function findLlamaServer(root: string): Promise<string | null> {
  if (!existsSync(root)) return null
  const entries = await readdir(root, { withFileTypes: true })
  for (const entry of entries) {
    const full = join(root, entry.name)
    if (entry.isFile() && entry.name.toLowerCase().endsWith(LLAMA_SERVER_EXE)) return full
    if (entry.isDirectory()) {
      const nested = await findLlamaServer(full)
      if (nested !== null) return nested
    }
  }
  return null
}

function findLlamaServerSync(root: string): string | null {
  let entries: Dirent[]
  try {
    entries = readdirSync(root, { withFileTypes: true })
  } catch {
    return null
  }
  for (const entry of entries) {
    const full = join(root, entry.name)
    if (entry.isFile() && entry.name.toLowerCase().endsWith(LLAMA_SERVER_EXE)) return full
    if (entry.isDirectory()) {
      const nested = findLlamaServerSync(full)
      if (nested !== null) return nested
    }
  }
  return null
}

async function fileSize(path: string): Promise<number> {
  try {
    return (await stat(path)).size
  } catch {
    return 0
  }
}

function waitForExit(child: ChildProcess): Promise<void> {
  if (child.exitCode !== null || child.signalCode !== null) return Promise.resolve()
  return new Promise((resolve) => {
    const done = (): void => resolve()
    child.once('exit', done)
    child.once('error', done)
  })
}

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    const onAbort = (): void => {
      clearTimeout(timer)
      reject(signal.reason instanceof Error ? signal.reason : new GenerationCancelledError())
    }
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

/** The releases of a GitHub API answer, keeping only well-formed tags and asset names. */
function releaseListings(decoded: unknown): LlamaCppReleaseListing[] {
  if (!Array.isArray(decoded)) return []
  const out: LlamaCppReleaseListing[] = []
  for (const item of decoded as unknown[]) {
    if (typeof item !== 'object' || item === null) continue
    const record = item as Record<string, unknown>
    const tag = record['tag_name']
    if (typeof tag !== 'string') continue
    const assets = Array.isArray(record['assets']) ? (record['assets'] as unknown[]) : []
    out.push({
      tag_name: tag,
      draft: record['draft'] === true,
      // Each asset's size and digest too, which an archive's download is held to.
      assets: assets.flatMap((asset) => {
        if (typeof asset !== 'object' || asset === null) return []
        const fields = asset as Record<string, unknown>
        const name = fields['name']
        if (typeof name !== 'string') return []
        const size = fields['size']
        const digest = fields['digest']
        return [
          {
            name,
            ...(typeof size === 'number' ? { size } : {}),
            ...(typeof digest === 'string' ? { digest } : {})
          }
        ]
      })
    })
  }
  return out
}

async function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | null = null
  try {
    return await Promise.race([
      promise,
      new Promise<never>((_resolve, reject) => {
        timer = setTimeout(() => reject(new Error('Request timed out.')), ms)
      })
    ])
  } finally {
    if (timer !== null) clearTimeout(timer)
  }
}

/** The codes a dropped or refused connection carries; any other coded error of a download is the file system's. */
const CONNECTION_ERROR = /^(?:ECONN|ENOTFOUND|EAI_|ETIMEDOUT|EPIPE|EHOSTUNREACH|ENETUNREACH|UND_ERR)/u

/**
 * Why a model's download failed, as the model list and a load may show it: the app's own sentence as it is, and for
 * anything Node or the network said (its words name a folder of this computer or an address) a sentence of the app's.
 */
export function localEnhancerDownloadFailure(error: unknown): string {
  if (!(error instanceof Error)) return LOCAL_ENHANCER_DOWNLOAD_SENTENCES.noConnection
  const code = (error as NodeJS.ErrnoException).code
  if (typeof code === 'string') {
    return CONNECTION_ERROR.test(code) ? LOCAL_ENHANCER_DOWNLOAD_SENTENCES.noConnection : LOCAL_ENHANCER_DOWNLOAD_SENTENCES.notWritten
  }
  // `fetch` and a body cut short both fail with a TypeError, whose cause names the host.
  if (error instanceof TypeError || error.message.length === 0) return LOCAL_ENHANCER_DOWNLOAD_SENTENCES.noConnection
  return error.message
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}
