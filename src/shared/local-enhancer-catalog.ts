import { z } from 'zod'
import { LOCAL_ENHANCER_HUB_FOLDER, LOCAL_ENHANCER_OWN_FILES_FOLDER } from './local-enhancer-own-files'
import {
  LOCAL_ENHANCER_ASSET_CATALOG,
  LOCAL_ENHANCER_MODEL_IDS,
  LOCAL_ENHANCER_MODELS,
  LOCAL_ENHANCER_RUNTIME_SPECS,
  LLAMA_CPP_BUILD_TAG,
  type LocalEnhancerModelId
} from './local-enhancer'

/**
 * Built-in AI · Text's model catalogue: the models MAIN downloads and launches with llama-server, as
 * data instead of code.
 *
 * The app ships it as `resources/local-enhancer/catalog.json`.
 *
 * **No URL, anywhere.** A file names a Hugging Face repository, a pinned revision (a 40-hex commit) and the path
 * inside it; MAIN builds the address from those (`resolve/<revision>/<path>`) and every download is checked against
 * the file's size and sha256. The remote path and the local name are separate: an entry's files land together in one
 * folder of the storage root's `models\`, `<folder>/<name>`.
 *
 * **The seven** (`LOCAL_ENHANCER_MODEL_IDS`) are entries with a `legacy` block. Their ids, labels, folders, file names
 * and launch facts are load-bearing (multi-gigabyte weights already sit under those names, and `local_enhancer_model_no`
 * indexes their order), so a catalogue that drops one or changes one of those facts is not read at all
 * (`localEnhancerLegacyProblems`). Their pins, descriptions, marks and `downloadable` may move.
 *
 * Once published this is a frozen format: unknown keys are stripped, never refused, so an older build still reads a
 * newer file, and a change of meaning is a new `schema` number published beside the old one.
 */

/** The format this build reads. A catalogue of another schema is ignored (the bundled copy stays in use). */
export const LOCAL_ENHANCER_CATALOG_SCHEMA = 1

/** The bundled copy, relative to the app's `resources/` folder. */
export const LOCAL_ENHANCER_CATALOG_RESOURCE = 'local-enhancer/catalog.json'

/** The largest catalogue the app reads (bytes): far above a real one, so a wrong file is not read in full. */
export const LOCAL_ENHANCER_CATALOG_MAX_BYTES = 1_000_000

export const LOCAL_ENHANCER_CATALOG_MAX_ENTRIES = 200
export const LOCAL_ENHANCER_CATALOG_MAX_FILES = 16

/**
 * Folder names under the storage root's `models\` no entry may take (compared ignoring case): the folder kept for the user's own GGUF files, and the one the models chosen on Hugging Face land in.
 */
export const LOCAL_ENHANCER_RESERVED_MODEL_FOLDERS = [LOCAL_ENHANCER_OWN_FILES_FOLDER, LOCAL_ENHANCER_HUB_FOLDER] as const

/** What a file is to the launch: the weights (`-m`), the projector (`--mmproj`), a chat template, or a config file. */
export const LOCAL_ENHANCER_FILE_ROLES = ['model', 'mmproj', 'chat_template', 'config'] as const
export type LocalEnhancerFileRole = (typeof LOCAL_ENHANCER_FILE_ROLES)[number]

/** The extension each role's file must carry. */
export const LOCAL_ENHANCER_ROLE_EXTENSIONS: Readonly<Record<LocalEnhancerFileRole, readonly string[]>> = {
  model: ['.gguf'],
  mmproj: ['.gguf'],
  chat_template: ['.jinja'],
  config: ['.json']
}

/** `current`, or `older`: kept and still loading, but superseded by newer entries (the model list says so). */
export const LOCAL_ENHANCER_CATALOG_STATUSES = ['current', 'older'] as const
export type LocalEnhancerCatalogStatus = (typeof LOCAL_ENHANCER_CATALOG_STATUSES)[number]

const HEX64 = /^[0-9a-f]{64}$/
export const HUGGING_FACE_REVISION = /^[0-9a-f]{40}$/
/** `owner/name`, as Hugging Face spells a repository: letters, digits, `.`, `_` and `-`. */
export const HUGGING_FACE_REPOSITORY = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/
/** A path inside a repository: segments of safe characters joined by `/`, never `.` or `..`. */
const REMOTE_SEGMENT = /^[A-Za-z0-9_][A-Za-z0-9 ._+()-]{0,199}$/
/** The local file name: one segment, no separator. */
const LOCAL_NAME = /^[A-Za-z0-9_][A-Za-z0-9._+()-]{0,199}$/
/** The folder under `models\`: one segment. */
const FOLDER = /^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$/
/** snake_case, as the seven are: never `:` (an own file's id is `own:<16 hex>`) and never a separator. */
export const LOCAL_ENHANCER_CATALOG_ID = /^[a-z][a-z0-9_]{0,63}$/
/** A reasoning effort a template reads (`low`, `medium`, `xhigh`). */
const EFFORT = /^[a-z]{1,16}$/
/** The runtime's variant label (`gemma4-e4b`, `qwen3.5-4b-vision`). */
const VARIANT = /^[a-z0-9][a-z0-9._-]{0,63}$/

/** The largest context the format takes (tokens). */
export const LOCAL_ENHANCER_CATALOG_MAX_CONTEXT = 2_097_152

function isRemotePath(path: string): boolean {
  if (path.length === 0 || path.length > 400) return false
  return path.split('/').every((segment) => REMOTE_SEGMENT.test(segment) && segment !== '.' && segment !== '..')
}

function hasRoleExtension(role: LocalEnhancerFileRole, name: string): boolean {
  const lower = name.toLowerCase()
  return LOCAL_ENHANCER_ROLE_EXTENSIONS[role].some((extension) => lower.endsWith(extension))
}

/** Text the catalogue shows (a name, a description): plain text, never markup, never an address. */
const plainText = (max: number) => z.string().trim().min(1).max(max)

export const localEnhancerCatalogFileSchema = z
  .object({
    role: z.enum(LOCAL_ENHANCER_FILE_ROLES),
    /** The Hugging Face repository, `owner/name`. */
    repository: z.string().regex(HUGGING_FACE_REPOSITORY),
    /** The commit the file is read at: a pinned revision, so the bytes never move under the sha256. */
    revision: z.string().regex(HUGGING_FACE_REVISION),
    /** The file's path inside the repository. */
    path: z.string().refine(isRemotePath, 'not a plain path inside a repository'),
    /** Its name in the entry's folder: one segment. */
    name: z.string().regex(LOCAL_NAME),
    size: z.number().int().positive().max(Number.MAX_SAFE_INTEGER),
    /** Lower-case hex: the file's sha256 (Hugging Face's LFS object id, or computed for a small git-stored file). */
    sha256: z.string().regex(HEX64)
  })
  .superRefine((file, context) => {
    if (!hasRoleExtension(file.role, file.name)) {
      context.addIssue({ code: 'custom', path: ['name'], message: `not a ${file.role} file's name` })
    }
  })
export type LocalEnhancerCatalogFile = z.infer<typeof localEnhancerCatalogFileSchema>

/**
 * What the model does, as measured (or as the entry's own card or family says, when `tested` is false). Never
 * guessed for an entry: a capability no one read is false.
 */
export const localEnhancerCatalogCapabilitiesSchema = z.object({
  /** It reads pictures through its projector. */
  images: z.boolean(),
  /** It reads a video as frames. */
  videoFrames: z.boolean(),
  /** Its projector also takes audio. */
  audio: z.boolean(),
  /** It thinks before answering (the app's `supportsThinking`). */
  thinks: z.boolean(),
  /** Its template takes `chat_template_kwargs.enable_thinking`, so thinking can be switched (`supportsThinkingToggle`). */
  thinkingSwitch: z.boolean(),
  /** The `reasoning_effort` levels its template reads; empty when it reads none. */
  reasoningEfforts: z.array(z.string().regex(EFFORT)).max(6)
})

/** What only the seven carry: where they stand in `LOCAL_ENHANCER_MODEL_IDS`, and the runtime's names for them. */
export const localEnhancerLegacySchema = z.object({
  /** The index `local_enhancer_model_no` stores. */
  index: z.number().int().nonnegative().max(LOCAL_ENHANCER_MODEL_IDS.length - 1),
  /** The status line's name (`LocalEnhancerRuntimeSpec.displayName`), which differs from the label for some. */
  displayName: plainText(120),
  variant: z.string().regex(VARIANT)
})

export const localEnhancerCatalogEntrySchema = z
  .object({
    id: z.string().regex(LOCAL_ENHANCER_CATALOG_ID),
    /** The label the pickers show. */
    name: plainText(120),
    description: plainText(600),
    status: z.enum(LOCAL_ENHANCER_CATALOG_STATUSES),
    /** Present on the seven only. */
    legacy: localEnhancerLegacySchema.optional(),
    /**
     * False only on one of the seven whose repository is gone, renamed or gated: its files on disk still load, and the
     * model list says it can no longer be downloaded. Absent means true.
     */
    downloadable: z.boolean().default(true),
    /** The folder under the storage root's `models\` every file of the entry lands in. */
    folder: z.string().regex(FOLDER),
    files: z.array(localEnhancerCatalogFileSchema).min(1).max(LOCAL_ENHANCER_CATALOG_MAX_FILES),
    /** Every file's size, summed. */
    totalBytes: z.number().int().positive().max(Number.MAX_SAFE_INTEGER),
    /** The `-c` the app launches it with, and the window the agent knows for it (the `known`). */
    contextLength: z.number().int().min(512).max(LOCAL_ENHANCER_CATALOG_MAX_CONTEXT),
    /** The oldest llama.cpp build it runs on (`b<number>`). */
    minBuild: z.string().regex(LLAMA_CPP_BUILD_TAG),
    /** The graphics memory it took at `contextLength`, measured, in GB; null when no one measured it. */
    memoryGb: z.number().positive().max(512).nullable(),
    /** Loaded and answered on a real llama-server from exactly these files. */
    tested: z.boolean(),
    /**
     * The entry's place among the setup page's own picks, 1 the best; absent on an entry it never suggests. A
     * pick sees pictures, is no uncensored or older model, and carries a licence that allows any use.
     */
    setupRank: z.number().int().positive().max(99).optional(),
    capabilities: localEnhancerCatalogCapabilitiesSchema
  })
  .superRefine((entry, context) => {
    const issue = (path: (string | number)[], message: string): void => {
      context.addIssue({ code: 'custom', path, message })
    }
    const sum = entry.files.reduce((total, file) => total + file.size, 0)
    if (sum !== entry.totalBytes) issue(['totalBytes'], `the files add up to ${sum} bytes`)
    const names = new Set<string>()
    for (const file of entry.files) {
      // Windows reads two spellings as one file.
      const key = file.name.toLowerCase()
      if (names.has(key)) issue(['files'], `${file.name} twice`)
      names.add(key)
    }
    const count = (role: LocalEnhancerFileRole): number => entry.files.filter((file) => file.role === role).length
    if (count('model') !== 1) issue(['files'], 'not exactly one model file')
    if (count('mmproj') > 1) issue(['files'], 'more than one projector')
    if (count('chat_template') > 1) issue(['files'], 'more than one chat template')
    const { capabilities } = entry
    if (capabilities.images !== (count('mmproj') === 1)) issue(['capabilities', 'images'], 'pictures need a projector, and a projector is for pictures')
    if (capabilities.videoFrames && !capabilities.images) issue(['capabilities', 'videoFrames'], 'video frames are pictures')
    if (capabilities.audio && count('mmproj') === 0) issue(['capabilities', 'audio'], 'audio needs a projector')
    if (new Set(capabilities.reasoningEfforts).size !== capabilities.reasoningEfforts.length) {
      issue(['capabilities', 'reasoningEfforts'], 'a level twice')
    }
    if (!entry.downloadable && entry.legacy === undefined) issue(['downloadable'], 'only one of the seven may be kept undownloadable')
    if (LOCAL_ENHANCER_RESERVED_MODEL_FOLDERS.some((reserved) => reserved === entry.folder.toLowerCase())) {
      issue(['folder'], `${entry.folder} is kept for another use`)
    }
  })
export type LocalEnhancerCatalogEntry = z.infer<typeof localEnhancerCatalogEntrySchema>

export const localEnhancerCatalogSchema = z
  .object({
    schema: z.literal(LOCAL_ENHANCER_CATALOG_SCHEMA),
    /** Raised by every published change; the highest revision that parses is the one in use. */
    revision: z.number().int().positive().max(Number.MAX_SAFE_INTEGER),
    entries: z.array(localEnhancerCatalogEntrySchema).min(LOCAL_ENHANCER_MODEL_IDS.length).max(LOCAL_ENHANCER_CATALOG_MAX_ENTRIES)
  })
  .superRefine((catalog, context) => {
    const ids = new Set<string>()
    const folders = new Set<string>()
    const indexes = new Set<number>()
    for (const entry of catalog.entries) {
      if (ids.has(entry.id)) context.addIssue({ code: 'custom', path: ['entries'], message: `${entry.id} twice` })
      ids.add(entry.id)
      // One folder is one entry's: a Delete then never takes a file another entry needs.
      const folder = entry.folder.toLowerCase()
      if (folders.has(folder)) context.addIssue({ code: 'custom', path: ['entries'], message: `${entry.folder} is two entries' folder` })
      folders.add(folder)
      if (entry.legacy !== undefined) {
        if (indexes.has(entry.legacy.index)) context.addIssue({ code: 'custom', path: ['entries'], message: `legacy index ${entry.legacy.index} twice` })
        indexes.add(entry.legacy.index)
      }
    }
    for (const problem of localEnhancerLegacyProblems(catalog.entries)) {
      context.addIssue({ code: 'custom', path: ['entries'], message: problem })
    }
  })
export type LocalEnhancerCatalog = z.infer<typeof localEnhancerCatalogSchema>

/** An entry's file of one role, or null. */
export function localEnhancerCatalogFileOf(
  entry: Pick<LocalEnhancerCatalogEntry, 'files'>,
  role: LocalEnhancerFileRole
): LocalEnhancerCatalogFile | null {
  return entry.files.find((file) => file.role === role) ?? null
}

/**
 * The facts of one of the seven that may never change: identity, where its files sit, how it is launched and what
 * the app says it can do. Pins, descriptions, marks, memory and `downloadable` are not among them.
 */
export interface LocalEnhancerLegacyFacts {
  readonly index: number
  readonly name: string
  readonly displayName: string
  readonly variant: string
  readonly folder: string
  readonly modelFile: string
  readonly mmprojFile: string | null
  readonly chatTemplateFile: string | null
  /** Every file name of the entry, sorted. */
  readonly files: readonly string[]
  readonly contextLength: number
  readonly images: boolean
  readonly videoFrames: boolean
  readonly thinks: boolean
  readonly thinkingSwitch: boolean
}

/** The seven's facts as `src/shared/local-enhancer.ts` holds them. */
export function expectedLegacyFacts(id: LocalEnhancerModelId): LocalEnhancerLegacyFacts {
  const model = LOCAL_ENHANCER_MODELS.find((one) => one.id === id)
  const runtime = LOCAL_ENHANCER_RUNTIME_SPECS[id]
  if (model === undefined) throw new Error(`${id} is not one of the seven`)
  const folders = new Set(LOCAL_ENHANCER_ASSET_CATALOG[id].map((asset) => asset.targetFolder))
  if (folders.size !== 1 || !folders.has(runtime.assetsFolder)) throw new Error(`${id}'s files are not in one folder`)
  return {
    index: LOCAL_ENHANCER_MODEL_IDS.indexOf(id),
    name: model.label,
    displayName: runtime.displayName,
    variant: runtime.variant,
    folder: runtime.assetsFolder,
    modelFile: runtime.modelFile,
    mmprojFile: runtime.mmprojFile,
    chatTemplateFile: runtime.chatTemplateFile,
    files: [...LOCAL_ENHANCER_ASSET_CATALOG[id].flatMap((asset) => asset.files)].sort(),
    contextLength: model.contextLength,
    images: model.supportsImage,
    videoFrames: model.supportsVideo,
    thinks: model.supportsThinking,
    thinkingSwitch: model.supportsThinkingToggle
  }
}

/** The same facts read from a catalogue entry (null for an entry that is not one of the seven). */
export function entryLegacyFacts(entry: LocalEnhancerCatalogEntry): LocalEnhancerLegacyFacts | null {
  if (entry.legacy === undefined) return null
  return {
    index: entry.legacy.index,
    name: entry.name,
    displayName: entry.legacy.displayName,
    variant: entry.legacy.variant,
    folder: entry.folder,
    modelFile: localEnhancerCatalogFileOf(entry, 'model')?.name ?? '',
    mmprojFile: localEnhancerCatalogFileOf(entry, 'mmproj')?.name ?? null,
    chatTemplateFile: localEnhancerCatalogFileOf(entry, 'chat_template')?.name ?? null,
    files: entry.files.map((file) => file.name).sort(),
    contextLength: entry.contextLength,
    images: entry.capabilities.images,
    videoFrames: entry.capabilities.videoFrames,
    thinks: entry.capabilities.thinks,
    thinkingSwitch: entry.capabilities.thinkingSwitch
  }
}

/**
 * Why a list of entries does not hold the seven unchanged, one line each; empty when it does. Every one of the seven
 * must be there, under its id, with a legacy block, and its facts equal to `expectedLegacyFacts`; no other entry may
 * carry a legacy block.
 */
export function localEnhancerLegacyProblems(entries: readonly LocalEnhancerCatalogEntry[]): string[] {
  const problems: string[] = []
  for (const id of LOCAL_ENHANCER_MODEL_IDS) {
    const entry = entries.find((one) => one.id === id)
    if (entry === undefined) {
      problems.push(`${id}, one of the seven, is missing`)
      continue
    }
    const found = entryLegacyFacts(entry)
    if (found === null) {
      problems.push(`${id}, one of the seven, has no legacy block`)
      continue
    }
    const expected = expectedLegacyFacts(id)
    for (const key of Object.keys(expected) as (keyof LocalEnhancerLegacyFacts)[]) {
      if (JSON.stringify(found[key]) !== JSON.stringify(expected[key])) {
        problems.push(`${id}: ${key} is ${JSON.stringify(found[key])}, the app's is ${JSON.stringify(expected[key])}`)
      }
    }
  }
  for (const entry of entries) {
    if (entry.legacy !== undefined && !(LOCAL_ENHANCER_MODEL_IDS as readonly string[]).includes(entry.id)) {
      problems.push(`${entry.id} carries a legacy block but is not one of the seven`)
    }
  }
  return problems
}

/** Whether any string or key in a parsed JSON value carries an address (`://`). A catalogue never does. */
function containsAddress(value: unknown): boolean {
  if (typeof value === 'string') return value.includes('://')
  if (Array.isArray(value)) return value.some(containsAddress)
  if (typeof value === 'object' && value !== null) {
    return Object.entries(value).some(([key, inner]) => key.includes('://') || containsAddress(inner))
  }
  return false
}

/**
 * A catalogue from its text, or null when it is not one this build reads: past the size limit, not JSON, an address
 * anywhere, another schema, a rule of the format broken, or the seven not held unchanged.
 */
export function parseLocalEnhancerCatalog(text: string): LocalEnhancerCatalog | null {
  if (text.length > LOCAL_ENHANCER_CATALOG_MAX_BYTES) return null
  let json: unknown
  try {
    json = JSON.parse(text) as unknown
  } catch {
    return null
  }
  if (containsAddress(json)) return null
  const parsed = localEnhancerCatalogSchema.safeParse(json)
  return parsed.success ? parsed.data : null
}

