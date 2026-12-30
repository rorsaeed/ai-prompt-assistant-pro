import { createHash } from 'node:crypto'
import type { Dirent } from 'node:fs'
import { mkdir, readFile, readdir, realpath, stat } from 'node:fs/promises'
import { homedir } from 'node:os'
import { basename, dirname, extname, isAbsolute, join, relative, resolve } from 'node:path'
import {
  ggufPlainText,
  planGgufFolderFacts,
  classifyGguf,
  type GgufFileFacts,
  type GgufFolderEntry,
  type GgufHeaderRefusal,
  type GgufHeaderResult,
  type GgufOffered,
  type GgufNotOffered,
  type GgufPairing
} from '@shared/gguf-models'
import {
  LOCAL_ENHANCER_OWN_FILE_PREFIX,
  LOCAL_ENHANCER_OWN_FILES_FOLDER,
  LOCAL_ENHANCER_OWN_FILES_MAX_DEPTH,
  LOCAL_ENHANCER_OWN_FILES_MAX_ENTRIES,
  LOCAL_ENHANCER_OWN_FILES_MAX_GGUF,
  LOCAL_ENHANCER_OWN_FILE_SENTENCES,
  LOCAL_ENHANCER_OWN_FOLDER_PROBLEMS_MAX,
  LOCAL_ENHANCER_OWN_FOLDERS_MAX,
  isLocalEnhancerOwnFileId,
  type LocalEnhancerOwnFolderKind,
  type LocalEnhancerOwnFolderState
} from '@shared/local-enhancer-own-files'
import { readGgufHeader } from './gguf-header'
import { localEnhancerReadsOtherApps, localEnhancerWriteProblem, type LocalEnhancerIsolation } from './local-enhancer-isolation'

/**
 * Built-in AI · Text's own files in MAIN: the user's GGUF files, found in three kinds of folder and used
 * where they are. This module only ever looks: a directory listing, a stat, a real path, the header reader (read
 * only), and LM Studio's `settings.json` read as text. Nothing under any folder it reads is written, renamed, moved
 * or deleted; the one folder it makes is the app's own folder for the user's files, under the storage root, and only
 * when the user asks to open it.
 *
 * The folders, in order:
 * 1. the app's own folder for them (`<storage root>\models\your_gguf_files`, kept through an update with `models\`);
 * 2. the folders the user added through MAIN's dialog (`local_enhancer_own_folders`, machine-only);
 * 3. LM Studio's model folder (its `settings.json` `downloadsFolder`, else `~\.lmstudio\models`), behind its own
 *    switch (`local_enhancer_lmstudio_files`, on unless set false), read only in a real launch.
 *
 * Each is walked to a bounded depth and entry count, links that leave it are not followed, the app's data folders and
 * the storage root are never entered from another folder, and each `.gguf` is classified by the header reader and rules,
 * one folder at a time (a projector is never paired across folders). A header is read once per path, size and
 * modification time: a refresh reads only what changed. Each model gets an opaque id (`own:<16 hex>`, a hash of where
 * it is) and a display name; MAIN alone maps the id back to its files.
 */

// ── What the runtime and the id check read ───────────────────

/** How MAIN launches a listed own file: the file in place, its projector, the context the measured rule gives it. */
export interface LocalEnhancerOwnLaunch {
  readonly id: string
  /** Its display name (the header's name, else the file's): plain text. */
  readonly name: string
  /** `-m`: the file, or a split set's first part (llama-server finds the rest beside it). */
  readonly modelPath: string
  /** `--mmproj`: the projector the pairing rules matched with it in its own folder, or null. */
  readonly projectorPath: string | null
  /** `-c`: min(trained context, 32,768), the measured rule. */
  readonly contextLength: number
}

/** What the running server said of a loaded own file (`GET /props`), kept for the session. */
export interface LocalEnhancerOwnConfirmed {
  /** `default_generation_settings.n_ctx`; null when it did not say. */
  readonly contextLength: number | null
  readonly vision: boolean
  readonly audio: boolean
  /** A projector was given, and the server refused it or took no pictures: the file runs text-only. */
  readonly picturesOff: boolean
}

/** The runtime's view of the own files: what it may launch, and what it was told once one was loaded. */
export interface LocalEnhancerOwnFileSource {
  /** The listed file, from the last walk (no disk read); null when MAIN does not list `id`. */
  listed(id: string): LocalEnhancerOwnLaunch | null
  /**
   * The launch of `id`, its files looked at again first (after one walk, if none ran yet): the app's sentence when it
   * is not listed, or a part or its projector vanished or changed since it was listed.
   */
  prepare(id: string): Promise<{ readonly ok: true; readonly launch: LocalEnhancerOwnLaunch } | { readonly ok: false; readonly problem: string }>
  /** Keeps what the server said of a loaded file, for as long as the file stays as it was listed. */
  confirm(id: string, facts: LocalEnhancerOwnConfirmed): void
}

/**
 * What the rest of the app reads of a listed own file — the pickers' list, the prompt writer's and the
 * agent's requests, the agent's window — from the last walk, with what the server said once it was loaded. No disk read.
 */
export interface LocalEnhancerOwnFileFacts {
  /** The listed file as the model list shows it; null when MAIN does not list `id`. */
  model(id: string): LocalEnhancerOwnFileView | null
  /** Every listed file, in the list's order. */
  models(): readonly LocalEnhancerOwnFileView[]
  /** The list once one walk has ended (a walk now if none ran yet). */
  current(): Promise<void>
}

// ── The list as the model list shows it ──────────────────────

export interface LocalEnhancerOwnFileView {
  readonly id: string
  readonly name: string
  /** The file's own name (plain text), never its folder. */
  readonly fileName: string
  readonly folderId: string
  readonly folderKind: LocalEnhancerOwnFolderKind
  /** Every part's size, summed. */
  readonly bytes: number
  readonly parts: number
  readonly architecture: string | null
  readonly quantisation: string | null
  /** The trained context its header names. */
  readonly trainedContext: number
  /** The `-c` it is launched with. */
  readonly contextLength: number
  /** the pairing rules matched a projector with it in its folder. */
  readonly projector: boolean
  readonly pairing: GgufPairing['reason']
  readonly thinkingSwitch: boolean
  readonly confirmed: LocalEnhancerOwnConfirmed | null
}

export interface LocalEnhancerOwnFolderProblem {
  readonly fileName: string
  /** The app's words for why the file is not offered. */
  readonly line: string
}

export interface LocalEnhancerOwnFolderView {
  readonly id: string
  readonly kind: LocalEnhancerOwnFolderKind
  /** Where it is, as text to show (null for LM Studio's when it was not found or is off). */
  readonly where: string | null
  readonly state: LocalEnhancerOwnFolderState
  /** Models offered from it. */
  readonly models: number
  /** GGUF files it holds that are no model (projectors, embedding models, later parts of a split model). */
  readonly skipped: number
  readonly problems: readonly LocalEnhancerOwnFolderProblem[]
  /** Problems beyond those named. */
  readonly moreProblems: number
  /** The walk stopped at its bounds: a part of it was not looked at. */
  readonly truncated: boolean
}

export interface LocalEnhancerOwnFilesView {
  /** A walk is under way. */
  readonly walking: boolean
  /** When the last walk ended; null before the first. */
  readonly walkedAt: number | null
  readonly files: readonly LocalEnhancerOwnFileView[]
  readonly folders: readonly LocalEnhancerOwnFolderView[]
  /** LM Studio's switch. */
  readonly lmStudio: boolean
}

// ── Options ──────────────────────────────────────────────────

/** The settings the walk reads, from the Local Enhancer's provider entry. */
export interface LocalEnhancerOwnFolderSettings {
  readonly folders: readonly string[]
  readonly lmStudio: boolean
}

export interface LocalEnhancerOwnFilesOptions {
  readonly policy: LocalEnhancerIsolation
  /** The storage root now (it can move): the app's own folder is under its `models\`, and it is never walked from another folder. */
  readonly storageRoot: () => string
  /** The app's data root: never walked from a folder, never added. */
  readonly dataRoot: () => string
  /** The app's own folders inside the data root (its data, generated and temp folders): never added. */
  readonly dataFolders: () => readonly string[]
  readonly settings: () => LocalEnhancerOwnFolderSettings
  /** The user's home, where LM Studio keeps `.lmstudio`. A test gives a synthetic one. */
  readonly home?: string
  readonly readHeader?: (path: string) => Promise<GgufHeaderResult>
  readonly now?: () => number
  /**
   * What the user chose on Hugging Face and is here complete, by its records: each is listed as a file of the
   * `downloaded` kind, run by its header as any own file is. Only the files a record names are looked at.
   */
  readonly downloads?: () => readonly LocalEnhancerOwnDownload[]
  /** Told when a walk ended, or a confirmation was kept (the model list is pushed again). */
  readonly onChange?: () => void
  /** The walk's bounds; the app's own by default (a test makes them small). */
  readonly limits?: Partial<LocalEnhancerOwnWalkLimits>
}

/** A complete download as the list takes it: its folder, its files' names, and what it was chosen as. */
export interface LocalEnhancerOwnDownload {
  readonly id: string
  readonly dir: string
  readonly files: readonly string[]
  /** Its file's name with its quantisation, so two quantisations of one model read apart in a picker. */
  readonly name: string
}

export interface LocalEnhancerOwnWalkLimits {
  readonly maxDepth: number
  readonly maxEntries: number
  readonly maxGguf: number
}

// ── Pure helpers ─────────────────────────────────────────────

/** A path compared as Windows compares it: resolved, and case-folded. */
function normalised(path: string): string {
  const full = resolve(path)
  return process.platform === 'win32' ? full.toLowerCase() : full
}

function hex16(text: string): string {
  return createHash('sha256').update(text).digest('hex').slice(0, 16)
}

/** An own file's id: a hash of where its first part is, stable across launches, never the path itself. */
export function localEnhancerOwnFileIdOf(path: string): string {
  return `${LOCAL_ENHANCER_OWN_FILE_PREFIX}${hex16(`apa-own-gguf\n${normalised(path)}`)}`
}

/** A folder's id: the app's own folder and LM Studio's keep one id wherever they are; an added folder's is its place. */
export function localEnhancerOwnFolderIdOf(kind: LocalEnhancerOwnFolderKind, path: string | null): string {
  return hex16(kind === 'added' && path !== null ? `apa-own-folder\nadded\n${normalised(path)}` : `apa-own-folder\n${kind}`)
}

/** Where `path` really is (through any link or junction), or `path` itself when it cannot be resolved. */
async function realOrSelf(path: string): Promise<string> {
  try {
    return await realpath(path)
  } catch {
    return path
  }
}

/** Where a path really is, also when only a folder above it exists yet (a root about to be made under a junction). */
async function realPlace(path: string): Promise<string> {
  const below: string[] = []
  let at = resolve(path)
  for (;;) {
    try {
      return join(await realpath(at), ...below)
    } catch {
      const parent = dirname(at)
      if (parent === at) return path
      below.unshift(basename(at))
      at = parent
    }
  }
}

function sameOrInside(root: string, path: string): boolean {
  const rel = relative(normalised(root), normalised(path))
  return rel === '' || (rel.length > 0 && !rel.startsWith('..') && !isAbsolute(rel))
}

/** The app's words for a file the folder holds that it does not offer, or null when it is simply no model. */
function problemLine(plan: GgufNotOffered, facts: GgufFileFacts | null): string | null {
  switch (plan.reason) {
    case 'unreadable':
      return refusalLine(plan.refusal)
    case 'split':
      return plan.problem === 'partMissing'
        ? 'is split into parts, and a part is missing beside it.'
        : plan.problem === 'partMismatch'
          ? 'is split into parts, and a part beside it belongs to another file.'
          : 'is split into parts that are not named as llama.cpp finds them.'
    case 'other':
      return facts?.reason === 'noChatTemplate'
        ? 'has no chat template, so it cannot be chatted with.'
        : 'is not a language model llama.cpp can run.'
    case 'projector':
    case 'embedding':
    case 'vocabulary':
    case 'splitPart':
      return null
  }
}

function refusalLine(refusal: GgufHeaderRefusal): string {
  switch (refusal) {
    case 'notGguf':
      return 'is not a GGUF file.'
    case 'unsupportedVersion':
      return 'is in a GGUF version llama.cpp does not read.'
    case 'truncated':
      return 'ends before its header does (an unfinished download?).'
    case 'pastLimit':
      return 'has a header larger than the app reads.'
    case 'malformed':
      return 'has a header the app cannot read.'
    case 'unreadable':
    case 'notAFile':
      return 'could not be opened.'
  }
}

// ── State ────────────────────────────────────────────────────

interface Signature {
  readonly size: number
  readonly mtimeMs: number
}

interface ListedFile {
  readonly view: Omit<LocalEnhancerOwnFileView, 'confirmed'>
  readonly launch: LocalEnhancerOwnLaunch
  /** Every part and the projector, as they were when listed. */
  readonly signatures: ReadonlyMap<string, Signature>
  readonly signatureKey: string
}

interface CachedHeader extends Signature {
  readonly entry: GgufFolderEntry
}

interface RootSpec {
  readonly kind: LocalEnhancerOwnFolderKind
  readonly id: string
  /** Null for LM Studio's when it is off or not found. */
  readonly path: string | null
  /** Set when the folder's state is known before any walk (LM Studio off or not found). */
  readonly fixedState?: LocalEnhancerOwnFolderState
}

interface GgufSeen {
  readonly dir: string
  readonly fileName: string
  readonly path: string
  readonly signature: Signature
}

const LMSTUDIO_SETTINGS_MAX_BYTES = 1024 * 1024

export class LocalEnhancerOwnFiles implements LocalEnhancerOwnFileSource, LocalEnhancerOwnFileFacts {
  private readonly options: LocalEnhancerOwnFilesOptions
  private readonly readHeader: (path: string) => Promise<GgufHeaderResult>
  private readonly now: () => number
  private readonly home: string
  private readonly limits: LocalEnhancerOwnWalkLimits
  private headers = new Map<string, CachedHeader>()
  private files = new Map<string, ListedFile>()
  private folders: LocalEnhancerOwnFolderView[] = []
  /** Why a complete download is not offered, in the app's words, by its id. */
  private downloadProblems = new Map<string, string>()
  private confirmations = new Map<string, { readonly key: string; readonly facts: LocalEnhancerOwnConfirmed }>()
  private walkedAt: number | null = null
  /** LM Studio's switch as the last walk read it (on before any walk, as the setting defaults). */
  private lmStudioOn = true
  private walking: Promise<void> | null = null
  private again = false

  constructor(options: LocalEnhancerOwnFilesOptions) {
    this.options = options
    this.readHeader = options.readHeader ?? ((path) => readGgufHeader(path))
    this.now = options.now ?? ((): number => Date.now())
    this.home = options.home ?? homedir()
    this.limits = {
      maxDepth: options.limits?.maxDepth ?? LOCAL_ENHANCER_OWN_FILES_MAX_DEPTH,
      maxEntries: options.limits?.maxEntries ?? LOCAL_ENHANCER_OWN_FILES_MAX_ENTRIES,
      maxGguf: options.limits?.maxGguf ?? LOCAL_ENHANCER_OWN_FILES_MAX_GGUF
    }
  }

  // ── The runtime's side ─────────────────────────────────────

  listed(id: string): LocalEnhancerOwnLaunch | null {
    return this.files.get(id)?.launch ?? null
  }

  async prepare(
    id: string
  ): Promise<{ readonly ok: true; readonly launch: LocalEnhancerOwnLaunch } | { readonly ok: false; readonly problem: string }> {
    if (!isLocalEnhancerOwnFileId(id)) return { ok: false, problem: LOCAL_ENHANCER_OWN_FILE_SENTENCES.gone }
    // A walk that fails lists nothing new: the file is then what the last walk said, or gone.
    await this.current().catch(() => undefined)
    const file = this.files.get(id)
    if (file === undefined) return { ok: false, problem: LOCAL_ENHANCER_OWN_FILE_SENTENCES.gone }
    for (const [path, listed] of file.signatures) {
      let now: Signature
      try {
        const info = await stat(path)
        if (!info.isFile()) return { ok: false, problem: LOCAL_ENHANCER_OWN_FILE_SENTENCES.vanished(file.launch.name) }
        now = { size: info.size, mtimeMs: info.mtimeMs }
      } catch {
        return { ok: false, problem: LOCAL_ENHANCER_OWN_FILE_SENTENCES.vanished(file.launch.name) }
      }
      if (now.size !== listed.size || now.mtimeMs !== listed.mtimeMs) {
        return { ok: false, problem: LOCAL_ENHANCER_OWN_FILE_SENTENCES.changed(file.launch.name) }
      }
    }
    return { ok: true, launch: file.launch }
  }

  confirm(id: string, facts: LocalEnhancerOwnConfirmed): void {
    const file = this.files.get(id)
    if (file === undefined) return
    this.confirmations.set(id, { key: file.signatureKey, facts })
    this.options.onChange?.()
  }

  model(id: string): LocalEnhancerOwnFileView | null {
    const file = this.files.get(id)
    return file === undefined ? null : { ...file.view, confirmed: this.confirmedOf(file) }
  }

  models(): readonly LocalEnhancerOwnFileView[] {
    return this.view().files
  }

  // ── The list ───────────────────────────────────────────────

  /** The list as it is now, with no disk read. */
  view(): LocalEnhancerOwnFilesView {
    return {
      walking: this.walking !== null,
      walkedAt: this.walkedAt,
      files: [...this.files.values()].map((file) => ({ ...file.view, confirmed: this.confirmedOf(file) })),
      folders: this.folders,
      lmStudio: this.lmStudioOn
    }
  }

  /** The list once one walk has ended: the one under way, the last one, or a walk now if none ran yet. */
  async current(): Promise<void> {
    if (this.walking !== null) await this.walking
    else if (this.walkedAt === null) await this.refresh()
  }

  /** Walks every folder again (a header is read again only when its file changed). Walks asked meanwhile join it. */
  refresh(): Promise<void> {
    if (this.walking !== null) {
      this.again = true
      return this.walking
    }
    const run = (async (): Promise<void> => {
      try {
        do {
          this.again = false
          await this.walkAll()
        } while (this.again)
      } finally {
        this.walking = null
      }
      this.options.onChange?.()
    })()
    this.walking = run
    // Said as it begins too: a drive that does not answer holds it for long, and the window shows that it reads.
    this.options.onChange?.()
    return run
  }

  /**
   * Looks at the downloads alone, after one ended or was deleted: they are on the app's own drive, while a walk of
   * the user's folders may wait for one that does not answer. A walk under way began before, so it runs once more.
   */
  async refreshDownloads(): Promise<void> {
    const downloads = new Map<string, ListedFile>()
    const headers = new Map<string, CachedHeader>()
    const problems = await this.readDownloads(downloads, headers)
    if (this.walking !== null) this.again = true
    // Put together only now, over the list as it is: a walk may have ended meanwhile, and what it found stays.
    this.headers = new Map([...this.headers, ...headers])
    this.files = new Map([...[...this.files].filter(([, file]) => file.view.folderKind !== 'downloaded'), ...downloads])
    this.downloadProblems = problems
  }

  /** Why a download that is complete is no model the app can offer, or null. */
  downloadProblem(id: string): string | null {
    return this.downloadProblems.get(id) ?? null
  }

  /** The app's own folder for the user's files, where it is now. */
  appFolder(): string {
    return join(this.options.storageRoot(), 'models', LOCAL_ENHANCER_OWN_FILES_FOLDER)
  }

  /**
   * Why `path` cannot be added, or null. Refused: anything but an existing folder; outside the test's own folder under
   * a test hook; the app's data root itself or one of its own folders in it; the storage root or anything in it (the
   * app's own models, sd.cpp's, and its folder for the user's files, already read); a folder already listed or inside
   * one; past the most folders.
   */
  async addFolderProblem(path: string): Promise<string | null> {
    const sentences = LOCAL_ENHANCER_OWN_FILE_SENTENCES
    if (!isAbsolute(path)) return sentences.notAFolder
    if (!this.mayRead(path)) return sentences.testEnvironment
    let real: string
    try {
      if (!(await stat(path)).isDirectory()) return sentences.notAFolder
      real = await realpath(path)
    } catch {
      return sentences.notAFolder
    }
    // Judged by its place as written and by where it leads (a junction), against each folder's both forms too.
    const places = [path, real]
    const meets = async (folders: readonly string[], test: (folder: string, place: string) => boolean): Promise<boolean> => {
      const forms = [...folders, ...(await Promise.all(folders.map(realOrSelf)))]
      return forms.some((folder) => places.some((place) => test(folder, place)))
    }
    const same = (a: string, b: string): boolean => normalised(a) === normalised(b)
    const dataRoot = this.options.dataRoot()
    if (await meets([dataRoot], same)) return sentences.dataRoot
    if (await meets(this.options.dataFolders(), sameOrInside)) return sentences.dataRoot
    if (await meets([this.options.storageRoot()], sameOrInside)) return sentences.storageRoot
    const listed = [...this.options.settings().folders, ...this.lmStudioListed()]
    if (await meets(listed, same)) return sentences.alreadyListed
    if (await meets(listed, sameOrInside)) return sentences.insideListed
    if (this.options.settings().folders.length >= LOCAL_ENHANCER_OWN_FOLDERS_MAX) return sentences.tooMany
    return null
  }

  /**
   * Why the storage root may not move to `root`, or null: the other half of `addFolderProblem`. The app
   * writes its models, its builds and sd.cpp's under the root, so it never becomes a folder of the user's or LM
   * Studio's, one inside it, or one that holds it. Judged from the settings, not the last walk, by each place as
   * written and where it leads.
   */
  async storageRootProblem(root: string): Promise<string | null> {
    const settings = this.options.settings()
    const places = [root, await realPlace(root)]
    const meets = async (folder: string): Promise<boolean> => {
      const forms = [folder, await realOrSelf(folder)]
      return forms.some((form) => places.some((place) => sameOrInside(form, place) || sameOrInside(place, form)))
    }
    for (const folder of settings.folders) {
      if (await meets(folder)) return LOCAL_ENHANCER_OWN_FILE_SENTENCES.rootMeetsOwn
    }
    const lmStudio = settings.lmStudio ? await this.findLmStudio() : null
    if (lmStudio !== null && (await meets(lmStudio))) return LOCAL_ENHANCER_OWN_FILE_SENTENCES.rootMeetsLmStudio
    return null
  }

  /** The added folder of `folderId` (only an added one can be removed), or null. */
  addedFolderOf(folderId: string): string | null {
    return this.options.settings().folders.find((folder) => localEnhancerOwnFolderIdOf('added', folder) === folderId) ?? null
  }

  /** The kind of the listed folder `folderId`, or null. */
  folderKindOf(folderId: string): LocalEnhancerOwnFolderKind | null {
    return this.folders.find((folder) => folder.id === folderId)?.kind ?? (this.addedFolderOf(folderId) !== null ? 'added' : null)
  }

  /**
   * The folder to open for `folderId`: the app's own folder (made first, the one write this module makes, under the
   * storage root and through the policy's write check), an added folder or LM Studio's that is there; null otherwise.
   */
  async folderToOpen(folderId: string): Promise<string | null> {
    if (folderId === localEnhancerOwnFolderIdOf('app', null)) {
      const folder = this.appFolder()
      if (localEnhancerWriteProblem(this.options.policy, folder) !== null) return null
      try {
        await mkdir(folder, { recursive: true })
      } catch {
        return null
      }
      return folder
    }
    const where =
      this.addedFolderOf(folderId) ??
      (folderId === localEnhancerOwnFolderIdOf('lmstudio', null) ? (this.lmStudioListed()[0] ?? null) : null)
    if (where === null || !this.mayRead(where)) return null
    try {
      return (await stat(where)).isDirectory() ? where : null
    } catch {
      return null
    }
  }

  // ── The walk ───────────────────────────────────────────────

  /** Under a test hook only inside the test's own folder; in a real launch anywhere the user named. */
  private mayRead(path: string): boolean {
    const policy = this.options.policy
    if (policy.mode === 'real') return true
    return policy.dataRoot !== null && sameOrInside(policy.dataRoot, path)
  }

  /** LM Studio's folder as the last walk found it (none when it is off or was not found). */
  private lmStudioListed(): string[] {
    const folder = this.folders.find((candidate) => candidate.kind === 'lmstudio')
    return folder?.where !== null && folder?.where !== undefined && folder.state === 'ready' ? [folder.where] : []
  }

  private async roots(): Promise<RootSpec[]> {
    const settings = this.options.settings()
    this.lmStudioOn = settings.lmStudio
    const roots: RootSpec[] = [{ kind: 'app', id: localEnhancerOwnFolderIdOf('app', null), path: this.appFolder() }]
    const seen = new Set<string>()
    for (const folder of settings.folders) {
      const key = normalised(folder)
      if (seen.has(key)) continue
      seen.add(key)
      roots.push({ kind: 'added', id: localEnhancerOwnFolderIdOf('added', folder), path: folder })
    }
    const lmStudioId = localEnhancerOwnFolderIdOf('lmstudio', null)
    if (!settings.lmStudio) roots.push({ kind: 'lmstudio', id: lmStudioId, path: null, fixedState: 'off' })
    else {
      const folder = await this.findLmStudio()
      roots.push(
        folder === null
          ? { kind: 'lmstudio', id: lmStudioId, path: null, fixedState: 'notFound' }
          : { kind: 'lmstudio', id: lmStudioId, path: folder }
      )
    }
    return roots
  }

  /**
   * LM Studio's model folder: its `settings.json` `downloadsFolder` when that is a folder, else `~\.lmstudio\models`;
   * null when neither is there. Never looked for under a test hook (`localEnhancerReadsOtherApps`).
   */
  private async findLmStudio(): Promise<string | null> {
    if (!localEnhancerReadsOtherApps(this.options.policy)) return null
    const base = join(this.home, '.lmstudio')
    const settingsFile = join(base, 'settings.json')
    try {
      const info = await stat(settingsFile)
      if (info.isFile() && info.size <= LMSTUDIO_SETTINGS_MAX_BYTES) {
        const parsed = JSON.parse(await readFile(settingsFile, 'utf8')) as unknown
        const named =
          typeof parsed === 'object' && parsed !== null ? (parsed as Record<string, unknown>)['downloadsFolder'] : undefined
        if (typeof named === 'string' && named.length > 0 && isAbsolute(named) && (await isFolder(named))) return named
      }
    } catch {
      // No settings, or settings the app cannot read: LM Studio's default folder is looked at instead.
    }
    const fallback = join(base, 'models')
    return (await isFolder(fallback)) ? fallback : null
  }

  private async walkAll(): Promise<void> {
    const roots = await this.roots()
    const files = new Map<string, ListedFile>()
    const headers = new Map<string, CachedHeader>()
    const folders: LocalEnhancerOwnFolderView[] = []
    for (const root of roots) {
      folders.push(await this.walkRoot(root, files, headers))
    }
    const downloadProblems = await this.readDownloads(files, headers)
    this.headers = headers
    this.files = files
    this.folders = folders
    this.downloadProblems = downloadProblems
    for (const [id, confirmation] of this.confirmations) {
      if (files.get(id)?.signatureKey !== confirmation.key) this.confirmations.delete(id)
    }
    this.walkedAt = this.now()
  }

  private async walkRoot(
    root: RootSpec,
    files: Map<string, ListedFile>,
    headers: Map<string, CachedHeader>
  ): Promise<LocalEnhancerOwnFolderView> {
    const empty = (state: LocalEnhancerOwnFolderState): LocalEnhancerOwnFolderView => ({
      id: root.id,
      kind: root.kind,
      where: root.path,
      state,
      models: 0,
      skipped: 0,
      problems: [],
      moreProblems: 0,
      truncated: false
    })
    if (root.fixedState !== undefined || root.path === null) return empty(root.fixedState ?? 'notFound')
    const rootPath = root.path
    if (!this.mayRead(rootPath)) return empty(root.kind === 'app' ? 'notMade' : 'unreadable')
    let rootReal: string
    try {
      if (!(await stat(rootPath)).isDirectory()) return empty('unreadable')
      rootReal = await realpath(rootPath)
    } catch {
      return empty(root.kind === 'app' ? 'notMade' : root.kind === 'lmstudio' ? 'notFound' : 'gone')
    }

    const seen = await this.walkTree(root, rootPath, rootReal)
    if (seen === null) return empty('unreadable')

    // One folder at a time: the pairing rules never pair across folders.
    const byDir = new Map<string, GgufSeen[]>()
    for (const file of seen.ggufs) {
      const list = byDir.get(file.dir) ?? []
      list.push(file)
      byDir.set(file.dir, list)
    }
    let models = 0
    let skipped = 0
    const problems: LocalEnhancerOwnFolderProblem[] = []
    let problemCount = 0
    for (const [dir, list] of byDir) {
      const entries: GgufFolderEntry[] = []
      const byName = new Map<string, GgufSeen>()
      for (const file of list) {
        byName.set(file.fileName, file)
        entries.push(await this.entryOf(file, headers))
      }
      const plan = planGgufFolderFacts(entries)
      const factsOf = new Map(entries.map((entry) => [entry.fileName, 'facts' in entry ? entry.facts : null]))
      for (const [fileName, item] of plan) {
        if (!item.offered) {
          const line = problemLine(item, factsOf.get(fileName) ?? null)
          if (line === null) skipped += 1
          else {
            problemCount += 1
            if (problems.length < LOCAL_ENHANCER_OWN_FOLDER_PROBLEMS_MAX) problems.push({ fileName: ggufPlainText(fileName), line })
          }
          continue
        }
        const listed = this.listedOf(root, dir, fileName, item, byName)
        if (listed === null || files.has(listed.launch.id)) continue
        files.set(listed.launch.id, listed)
        models += 1
      }
    }
    return {
      id: root.id,
      kind: root.kind,
      where: rootPath,
      state: 'ready',
      models,
      skipped,
      problems,
      moreProblems: problemCount - problems.length,
      truncated: seen.truncated
    }
  }

  /** The complete downloads, each by its own header and its own folder's plan. Answers why one is not offered. */
  private async readDownloads(files: Map<string, ListedFile>, headers: Map<string, CachedHeader>): Promise<Map<string, string>> {
    const problems = new Map<string, string>()
    const root: RootSpec = { kind: 'downloaded', id: localEnhancerOwnFolderIdOf('downloaded', null), path: null }
    for (const download of this.options.downloads?.() ?? []) {
      if (!this.mayRead(download.dir)) continue
      const byName = new Map<string, GgufSeen>()
      const entries: GgufFolderEntry[] = []
      try {
        for (const fileName of download.files) {
          const path = join(download.dir, fileName)
          const info = await stat(path)
          const seen: GgufSeen = { dir: download.dir, fileName, path, signature: { size: info.size, mtimeMs: info.mtimeMs } }
          byName.set(fileName, seen)
          entries.push(await this.entryOf(seen, headers))
        }
      } catch {
        // Gone since it was found complete: the next walk says so.
        continue
      }
      const first = download.files[0] ?? ''
      const item = planGgufFolderFacts(entries).get(first)
      const listed = item?.offered === true ? this.listedOf(root, download.dir, first, item, byName, download.name) : null
      if (listed !== null) {
        files.set(listed.launch.id, listed)
        continue
      }
      const entry = entries[0]
      const line = item === undefined || item.offered ? null : problemLine(item, entry !== undefined && 'facts' in entry ? entry.facts : null)
      problems.set(download.id, `This file ${line ?? 'is not a language model llama.cpp can run.'}`)
    }
    return problems
  }

  /** Every `.gguf` under the root, to the walk's bounds, never through a link that leaves it. Null: unreadable. */
  private async walkTree(
    root: RootSpec,
    rootPath: string,
    rootReal: string
  ): Promise<{ readonly ggufs: GgufSeen[]; readonly truncated: boolean } | null> {
    const ggufs: GgufSeen[] = []
    const visited = new Set<string>([normalised(rootReal)])
    const queue: { readonly dir: string; readonly depth: number }[] = [{ dir: rootPath, depth: 0 }]
    let entriesSeen = 0
    let truncated = false
    // The storage root (the app's models and sd.cpp's) is never entered from another folder, nor the app's data root
    // from a folder outside it; from a folder of the user's inside the data root, none of the app's own folders there.
    const dataRoot = this.options.dataRoot()
    const written =
      root.kind === 'app'
        ? []
        : [
            this.options.storageRoot(),
            ...(sameOrInside(dataRoot, rootPath) || sameOrInside(dataRoot, rootReal) ? this.options.dataFolders() : [dataRoot])
          ]
    // Each fence as written and where it really is; a folder is judged by where it really is too (a junction).
    const fenced = [...written, ...(await Promise.all(written.map(realOrSelf)))]
    if (fenced.some((fence) => sameOrInside(fence, rootPath) || sameOrInside(fence, rootReal))) return null
    if (root.kind !== 'app') {
      const dataRoots = [dataRoot, await realOrSelf(dataRoot)].map(normalised)
      if (dataRoots.includes(normalised(rootPath)) || dataRoots.includes(normalised(rootReal))) return null
    }
    walk: while (queue.length > 0) {
      const { dir, depth } = queue.shift()!
      let dirents: Dirent[]
      try {
        dirents = await readdir(dir, { withFileTypes: true })
      } catch {
        if (dir === rootPath) return null
        continue
      }
      dirents.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
      for (const dirent of dirents) {
        entriesSeen += 1
        if (entriesSeen > this.limits.maxEntries) {
          truncated = true
          break walk
        }
        const full = join(dir, dirent.name)
        let isDir = dirent.isDirectory()
        let isFile = dirent.isFile()
        let real = full
        if (dirent.isSymbolicLink()) {
          // A link (or a junction) is followed only when where it leads is inside the folder itself.
          try {
            real = await realpath(full)
            if (!sameOrInside(rootReal, real)) continue
            const info = await stat(real)
            isDir = info.isDirectory()
            isFile = info.isFile()
          } catch {
            continue
          }
        }
        if (isDir) {
          if (depth + 1 > this.limits.maxDepth) {
            truncated = true
            continue
          }
          let key: string
          try {
            key = normalised(dirent.isSymbolicLink() ? real : await realpath(full))
          } catch {
            continue
          }
          if (fenced.some((fence) => sameOrInside(fence, full) || sameOrInside(fence, key))) continue
          if (visited.has(key)) continue
          visited.add(key)
          queue.push({ dir: full, depth: depth + 1 })
          continue
        }
        if (!isFile || extname(dirent.name).toLowerCase() !== '.gguf') continue
        if (ggufs.length >= this.limits.maxGguf) {
          truncated = true
          break walk
        }
        try {
          const info = await stat(full)
          if (!info.isFile()) continue
          ggufs.push({ dir, fileName: dirent.name, path: full, signature: { size: info.size, mtimeMs: info.mtimeMs } })
        } catch {
          continue
        }
      }
    }
    return { ggufs, truncated }
  }

  /** A file's classification: the cached one while its size and modification time are as they were, else read now. */
  private async entryOf(file: GgufSeen, headers: Map<string, CachedHeader>): Promise<GgufFolderEntry> {
    const key = normalised(file.path)
    const known = this.headers.get(key) ?? headers.get(key)
    if (known !== undefined && known.size === file.signature.size && known.mtimeMs === file.signature.mtimeMs) {
      const entry = { ...known.entry, fileName: file.fileName }
      headers.set(key, { ...known, entry })
      return entry
    }
    const header = await this.readHeader(file.path)
    const entry: GgufFolderEntry = header.ok
      ? { fileName: file.fileName, facts: classifyGguf(header.header) }
      : { fileName: file.fileName, refusal: header.refusal }
    // A file that could not be opened (another program held it) says nothing of its header, so it is
    // tried again at the next walk; every other answer stands while the file stays as it is.
    if (header.ok || (header.refusal !== 'unreadable' && header.refusal !== 'notAFile')) {
      headers.set(key, { ...file.signature, entry })
    }
    return entry
  }

  private listedOf(
    root: RootSpec,
    dir: string,
    fileName: string,
    item: GgufOffered,
    byName: ReadonlyMap<string, GgufSeen>,
    chosenAs?: string
  ): ListedFile | null {
    const parts = item.parts.map((part) => byName.get(part))
    if (parts.some((part) => part === undefined)) return null
    const seenParts = parts as GgufSeen[]
    const projector = item.projector === null ? null : (byName.get(item.projector) ?? null)
    const modelPath = join(dir, fileName)
    const signatures = new Map<string, Signature>()
    for (const part of seenParts) signatures.set(part.path, part.signature)
    if (projector !== null) signatures.set(projector.path, projector.signature)
    const id = localEnhancerOwnFileIdOf(modelPath)
    const plainFile = ggufPlainText(fileName)
    const name = (chosenAs ?? item.facts.name ?? ggufPlainText(basename(fileName, extname(fileName)))) || plainFile
    const launch: LocalEnhancerOwnLaunch = {
      id,
      name,
      modelPath,
      projectorPath: projector?.path ?? null,
      contextLength: item.launch.contextLength
    }
    return {
      launch,
      signatures,
      signatureKey: [...signatures].map(([path, sig]) => `${normalised(path)}|${sig.size}|${sig.mtimeMs}`).join('\n'),
      view: {
        id,
        name,
        fileName: plainFile,
        folderId: root.id,
        folderKind: root.kind,
        bytes: seenParts.reduce((sum, part) => sum + part.signature.size, 0),
        parts: seenParts.length,
        architecture: item.facts.architecture,
        quantisation: item.facts.quantisation,
        trainedContext: item.facts.contextLength ?? item.launch.contextLength,
        contextLength: item.launch.contextLength,
        projector: projector !== null,
        pairing: item.pairing,
        thinkingSwitch: item.launch.thinkingSwitch
      }
    }
  }

  private confirmedOf(file: ListedFile): LocalEnhancerOwnConfirmed | null {
    const confirmation = this.confirmations.get(file.launch.id)
    return confirmation !== undefined && confirmation.key === file.signatureKey ? confirmation.facts : null
  }
}

async function isFolder(path: string): Promise<boolean> {
  try {
    return (await stat(path)).isDirectory()
  } catch {
    return false
  }
}
