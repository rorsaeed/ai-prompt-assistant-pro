/**
 * What a GGUF file is, which projector belongs to which model, and how the app starts a file of the user's own.
 * Pure: no Node, no file system. MAIN reads a header with `readGgufHeader` (`src/main/gguf-header.ts`)
 * and hands the result here; every rule below is the one measured (the measurements
 * § GGUF headers, § Projector pairing, § Context, § Thinking, § Decisions).
 *
 * A header's strings (`general.name`, a template, an architecture) are third-party text: kept plain here, shown as
 * plain text, and given to the agent's lead only inside `untrustedData`.
 */

/** GGUF's value types, by their id in the file (ggml's `gguf_type`). */
export const GGUF_VALUE_TYPES = [
  'u8',
  'i8',
  'u16',
  'i16',
  'u32',
  'i32',
  'f32',
  'bool',
  'string',
  'array',
  'u64',
  'i64',
  'f64'
] as const
export type GgufValueType = (typeof GGUF_VALUE_TYPES)[number]
export type GgufNumberType = Exclude<GgufValueType, 'bool' | 'string' | 'array'>

export type GgufScalar = number | boolean | string

/** One metadata value as the reader keeps it. */
export type GgufValue =
  | { readonly kind: 'number'; readonly type: GgufNumberType; readonly value: number }
  | { readonly kind: 'bool'; readonly value: boolean }
  /** `value` is null when the string was longer than the reader keeps (`maxStringBytes`): skipped, never read. */
  | { readonly kind: 'string'; readonly value: string | null; readonly byteLength: number }
  /**
   * An array keeps its element type and count only; its values only when it is small (`maxKeptArrayCount`). The
   * tokenizer's arrays (hundreds of thousands of strings) are skipped by their size and never materialised.
   */
  | {
      readonly kind: 'array'
      readonly elementType: Exclude<GgufValueType, 'array'>
      readonly count: number
      readonly values: readonly GgufScalar[] | null
    }

export interface GgufHeader {
  /** 2 or 3: the versions llama.cpp reads (1 is no longer read by it; a big-endian file reads as another number). */
  readonly version: number
  readonly tensorCount: number
  readonly metadata: ReadonlyMap<string, GgufValue>
  /** The byte offset where the metadata ends: the reader read nothing past it. */
  readonly metadataEnd: number
  readonly fileSize: number
}

export const GGUF_HEADER_REFUSALS = [
  /** It could not be opened or read (missing, no access). */
  'unreadable',
  /** Not a regular file (a folder, a device). */
  'notAFile',
  /** It does not begin with `GGUF`. */
  'notGguf',
  'unsupportedVersion',
  /** The file ends inside its metadata. */
  'truncated',
  /** The metadata runs past one of the reader's limits (`limit` names it). */
  'pastLimit',
  /** A value the format does not allow: an unknown type, a nested array, a duplicate or over-long key. */
  'malformed'
] as const
export type GgufHeaderRefusal = (typeof GGUF_HEADER_REFUSALS)[number]
export type GgufReadLimitName = 'headerBytes' | 'keyCount' | 'keyBytes'

export type GgufHeaderResult =
  | { readonly ok: true; readonly header: GgufHeader; readonly bytesRead: number }
  | {
      readonly ok: false
      readonly refusal: GgufHeaderRefusal
      readonly limit?: GgufReadLimitName
      /** For `unsupportedVersion`: the number the file gave. */
      readonly version?: number
      readonly bytesRead: number
    }

// ---------------------------------------------------------------------------------------------------------------
// Reading values

export function ggufInteger(metadata: ReadonlyMap<string, GgufValue>, key: string): number | null {
  const value = metadata.get(key)
  if (value?.kind !== 'number' || value.type === 'f32' || value.type === 'f64') return null
  return Number.isSafeInteger(value.value) ? value.value : null
}

export function ggufText(metadata: ReadonlyMap<string, GgufValue>, key: string): string | null {
  const value = metadata.get(key)
  return value?.kind === 'string' ? value.value : null
}

function ggufBool(metadata: ReadonlyMap<string, GgufValue>, key: string): boolean | null {
  const value = metadata.get(key)
  return value?.kind === 'bool' ? value.value : null
}

/** The longest model name the app keeps from `general.name`. */
export const GGUF_NAME_MAX_CHARS = 200

/** Marks that are not seen but turn the text after them round, or hide in it: directions, isolates, zero-width space. */
const HIDDEN_MARKS = /[\u061c\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]/g

/**
 * A header string or a file's name made plain for display: control characters become spaces, hidden marks go, runs of
 * space become one, cut to `max`.
 */
export function ggufPlainText(text: string, max = GGUF_NAME_MAX_CHARS): string {
  // `\s` also takes U+2028 and U+2029, the line and paragraph separators.
  // eslint-disable-next-line no-control-regex
  const plain = text.replace(/[\u0000-\u001f\u007f-\u009f]+/g, ' ').replace(HIDDEN_MARKS, '').replace(/\s+/g, ' ').trim()
  return plain.length > max ? plain.slice(0, max).trimEnd() : plain
}

/**
 * `general.file_type` (llama.cpp's `LLAMA_FTYPE`) as its usual name, for the ids seen in files here
 * (§ GGUF headers) and `ALL_F32`. Any other id is kept as a number with no name: the server's `/props`
 * `model_ftype` names it once the file is loaded.
 */
export const GGUF_FILE_TYPE_NAMES: Readonly<Record<number, string>> = {
  0: 'F32',
  1: 'F16',
  2: 'Q4_0',
  7: 'Q8_0',
  11: 'Q3_K_S',
  14: 'Q4_K_S',
  15: 'Q4_K_M',
  32: 'BF16'
}

// ---------------------------------------------------------------------------------------------------------------
// Classification

export const GGUF_FILE_KINDS = [
  /** A language model llama.cpp can run: the only kind the app offers. */
  'model',
  /** A multimodal projector (`clip`): offered only beside a model, as its `--mmproj`. */
  'projector',
  /** An embedding model: it loads and refuses to chat (HTTP 500). */
  'embedding',
  /** A vocabulary-only file: no tensors. */
  'vocabulary',
  /** A split model's later part: llama-server refuses it as `-m` and finds it from the first part. */
  'splitPart',
  /** Anything else (`reason` says what is missing). */
  'other'
] as const
export type GgufFileKind = (typeof GGUF_FILE_KINDS)[number]

export type GgufOtherReason = 'noArchitecture' | 'noChatTemplate' | 'noContextLength' | 'noEmbeddingLength'

export interface GgufChatTemplateFacts {
  readonly byteLength: number
  /**
   * The template names `enable_thinking` (the rule for a thinking switch). False when the template was longer than
   * the reader keeps: then the app cannot tell, and offers no switch.
   */
  readonly namesEnableThinking: boolean
}

export interface GgufSplitFacts {
  /** `split.no`: 0 for the first part. */
  readonly index: number
  /** `split.count`. */
  readonly count: number
}

export interface GgufProjectorFacts {
  /** `clip.projector_type`, else `clip.vision.projector_type`, else `clip.audio.projector_type`. */
  readonly projectorType: string | null
  readonly hasVision: boolean
  readonly hasAudio: boolean
  /** `clip.vision.projection_dim`: the text model's `embedding_length` it fits. */
  readonly visionDim: number | null
  /** `clip.audio.projection_dim`. */
  readonly audioDim: number | null
}

export interface GgufFileFacts {
  readonly kind: GgufFileKind
  /** Set when `kind` is `other`. */
  readonly reason?: GgufOtherReason
  /** `general.architecture` (`qwen35`, `gemma4`, `clip` …). */
  readonly architecture: string | null
  /** `general.name`, made plain (`ggufPlainText`); null when absent or empty. */
  readonly name: string | null
  readonly tensorCount: number
  readonly fileType: number | null
  /** `GGUF_FILE_TYPE_NAMES[fileType]`, else null. */
  readonly quantisation: string | null
  /** `<arch>.context_length`: the trained context. */
  readonly contextLength: number | null
  /** `<arch>.embedding_length`: the width a projector must match. */
  readonly embeddingLength: number | null
  /** Null when the file has no `tokenizer.chat_template`. */
  readonly chatTemplate: GgufChatTemplateFacts | null
  /** Null unless the file names `split.count` above 1 (or is a later part). */
  readonly split: GgufSplitFacts | null
  /** Set on a projector. */
  readonly projector: GgufProjectorFacts | null
}

function chatTemplateFacts(metadata: ReadonlyMap<string, GgufValue>): GgufChatTemplateFacts | null {
  const value = metadata.get('tokenizer.chat_template')
  if (value?.kind !== 'string') return null
  return {
    byteLength: value.byteLength,
    namesEnableThinking: value.value !== null && value.value.includes('enable_thinking')
  }
}

function splitFacts(metadata: ReadonlyMap<string, GgufValue>): GgufSplitFacts | null {
  const index = ggufInteger(metadata, 'split.no')
  const count = ggufInteger(metadata, 'split.count')
  if (index === null && count === null) return null
  if (index !== null && index > 0) return { index, count: count ?? 0 }
  if (count === null || count <= 1) return null
  return { index: index ?? 0, count }
}

function projectorFacts(metadata: ReadonlyMap<string, GgufValue>): GgufProjectorFacts {
  const projectorType =
    ggufText(metadata, 'clip.projector_type') ??
    ggufText(metadata, 'clip.vision.projector_type') ??
    ggufText(metadata, 'clip.audio.projector_type')
  const visionDim = ggufInteger(metadata, 'clip.vision.projection_dim')
  const audioDim = ggufInteger(metadata, 'clip.audio.projection_dim')
  return {
    projectorType,
    hasVision: ggufBool(metadata, 'clip.has_vision_encoder') ?? visionDim !== null,
    hasAudio: ggufBool(metadata, 'clip.has_audio_encoder') ?? false,
    visionDim,
    audioDim
  }
}

/**
 * What a file is, by its measured keys, in this order:
 * - a later split part: `split.no` above 0 (its only keys are the three `split.*`);
 * - a projector: `general.architecture` `clip`, or `general.type` `mmproj` (an older projector, Gemma 3's f32, has no
 *   `general.type`, so `clip` alone decides);
 * - no `general.architecture`: other;
 * - an embedding model: `<arch>.pooling_type` present;
 * - a vocabulary-only file: no tensors and not a split set's first part (the measurements found none here: not measured, the format's
 *   own meaning; `llama-gguf-split --no-tensor-first-split` writes a first part with none);
 * - other, when `<arch>.context_length` or `<arch>.embedding_length` is missing (llama.cpp needs both to load), or
 *   `tokenizer.chat_template` is (a model the app chats with has its template);
 * - else a language model.
 */
export function classifyGguf(header: GgufHeader): GgufFileFacts {
  const { metadata } = header
  const architecture = ggufText(metadata, 'general.architecture')
  const rawName = ggufText(metadata, 'general.name')
  const plainName = rawName === null ? '' : ggufPlainText(rawName)
  const fileType = ggufInteger(metadata, 'general.file_type')
  const arch = architecture ?? ''
  const base = {
    architecture,
    name: plainName === '' ? null : plainName,
    tensorCount: header.tensorCount,
    fileType,
    quantisation: fileType === null ? null : (GGUF_FILE_TYPE_NAMES[fileType] ?? null),
    contextLength: architecture === null ? null : ggufInteger(metadata, `${arch}.context_length`),
    embeddingLength: architecture === null ? null : ggufInteger(metadata, `${arch}.embedding_length`),
    chatTemplate: chatTemplateFacts(metadata),
    split: splitFacts(metadata),
    projector: null
  }
  if (base.split !== null && base.split.index > 0) return { ...base, kind: 'splitPart' }
  if (architecture === 'clip' || ggufText(metadata, 'general.type') === 'mmproj') {
    return { ...base, kind: 'projector', projector: projectorFacts(metadata) }
  }
  if (architecture === null || architecture === '') return { ...base, kind: 'other', reason: 'noArchitecture' }
  if (metadata.has(`${arch}.pooling_type`)) return { ...base, kind: 'embedding' }
  // A first split part may hold no tensors (`llama-gguf-split --no-tensor-first-split`): its tensors are in the later parts.
  if (header.tensorCount === 0 && base.split === null) return { ...base, kind: 'vocabulary' }
  if (base.contextLength === null || base.contextLength <= 0) return { ...base, kind: 'other', reason: 'noContextLength' }
  if (base.embeddingLength === null || base.embeddingLength <= 0) {
    return { ...base, kind: 'other', reason: 'noEmbeddingLength' }
  }
  if (base.chatTemplate === null) return { ...base, kind: 'other', reason: 'noChatTemplate' }
  return { ...base, kind: 'model' }
}

// ---------------------------------------------------------------------------------------------------------------
// Projector pairing

/**
 * The projector types seen working, with the model architectures they worked with (§ Projector pairing, § GGUF
 * headers). Only what was measured: a projector type or an architecture outside this table is judged by its width
 * and its folder alone. Gemma 4 E4B (`gemma4`) given Qwen3.5-4B's `qwen3vl_merger` projector, of the same width,
 * loaded and answered wrongly with no warning: that is the mismatch this table refuses.
 */
export const GGUF_MEASURED_PROJECTOR_FAMILIES: Readonly<Record<string, readonly string[]>> = {
  qwen3vl_merger: ['qwen35'],
  gemma3: ['gemma3'],
  gemma4v: ['gemma4'],
  gemma4uv: ['gemma4']
}

const MEASURED_ARCHITECTURES = new Set(Object.values(GGUF_MEASURED_PROJECTOR_FAMILIES).flat())

/** False only when the table knows both and they never went together. */
function familyAllows(projector: GgufProjectorFacts, architecture: string): boolean {
  if (projector.projectorType === null) return true
  const type = projector.projectorType
  const known = Object.hasOwn(GGUF_MEASURED_PROJECTOR_FAMILIES, type) ? GGUF_MEASURED_PROJECTOR_FAMILIES[type] : undefined
  if (known === undefined || !MEASURED_ARCHITECTURES.has(architecture)) return true
  return known.includes(architecture)
}

/** rule 2: the vision width, or for a projector that only hears the audio width, equals the model's. */
function widthFits(projector: GgufProjectorFacts, embeddingLength: number): boolean {
  if (projector.visionDim !== null) return projector.visionDim === embeddingLength
  return projector.audioDim !== null && projector.audioDim === embeddingLength
}

/** rule 3: F16 or BF16 first, then F32, then one whose type is not written, then a quantised one. */
function precisionRank(fileType: number | null): number {
  if (fileType === 1 || fileType === 32) return 0
  if (fileType === 0) return 1
  if (fileType === null) return 2
  return 3
}

function projectorIdentity(projector: GgufProjectorFacts): string {
  return JSON.stringify([
    projector.projectorType,
    projector.hasVision,
    projector.hasAudio,
    projector.visionDim,
    projector.audioDim
  ])
}

/** One file of a folder, by its name in that folder, with what its header says. */
export interface GgufFolderFile {
  readonly fileName: string
  readonly facts: GgufFileFacts
}

export type GgufPairing =
  | { readonly projector: string; readonly reason: 'paired' }
  /** No projector in the folder fits the model: it is offered text-only. */
  | { readonly projector: null; readonly reason: 'none' }
  /** Projectors fit, but the rule cannot tell which is the model's: none is given, never a guess. */
  | { readonly projector: null; readonly reason: 'ambiguous' }

function compareNames(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0
}

/**
 * Which projector belongs to which model, among the files of ONE folder (the caller groups by
 * folder, because a projector of the same width from another family answers wrongly in silence, so the app never
 * pairs across folders by itself). For each language model of the folder, by file name:
 * 1. A candidate is a projector whose width fits (rule 2) and whose measured family does not exclude the model's
 *    architecture (`GGUF_MEASURED_PROJECTOR_FAMILIES`).
 * 2. A projector that fits models of more than one architecture in the folder belongs to none of them: the rule
 *    cannot tell whose it is.
 * 3. Several candidates are taken as one projector in several precisions only when they agree on what they are
 *    (projector type, encoders, widths); then F16 / BF16, F32, unwritten, quantised, ties by file name (rule 3).
 *    Candidates that disagree: none.
 * 4. No candidate: the model is offered text-only (rule 4).
 */
export function pairGgufProjectors(files: readonly GgufFolderFile[]): ReadonlyMap<string, GgufPairing> {
  const models = files.filter((file) => file.facts.kind === 'model')
  const projectors = files.filter((file) => file.facts.kind === 'projector' && file.facts.projector !== null)
  const fits = (projector: GgufFolderFile, model: GgufFolderFile): boolean => {
    const facts = projector.facts.projector
    const { embeddingLength, architecture } = model.facts
    if (facts === null || embeddingLength === null || architecture === null) return false
    return widthFits(facts, embeddingLength) && familyAllows(facts, architecture)
  }
  const ambiguous = new Set<string>()
  for (const projector of projectors) {
    const architectures = new Set(models.filter((model) => fits(projector, model)).map((m) => m.facts.architecture))
    if (architectures.size > 1) ambiguous.add(projector.fileName)
  }
  const result = new Map<string, GgufPairing>()
  for (const model of [...models].sort((a, b) => compareNames(a.fileName, b.fileName))) {
    const fitting = projectors.filter((projector) => fits(projector, model))
    const candidates = fitting.filter((projector) => !ambiguous.has(projector.fileName))
    if (candidates.length === 0) {
      result.set(model.fileName, fitting.length > 0 ? { projector: null, reason: 'ambiguous' } : { projector: null, reason: 'none' })
      continue
    }
    const identities = new Set(candidates.map((projector) => projectorIdentity(projector.facts.projector!)))
    if (identities.size > 1) {
      result.set(model.fileName, { projector: null, reason: 'ambiguous' })
      continue
    }
    const best = [...candidates].sort(
      (a, b) =>
        precisionRank(a.facts.fileType) - precisionRank(b.facts.fileType) || compareNames(a.fileName, b.fileName)
    )[0]!
    result.set(model.fileName, { projector: best.fileName, reason: 'paired' })
  }
  return result
}

// ---------------------------------------------------------------------------------------------------------------
// Split files

const FIRST_PART = /^(.+)-00001-of-(\d{5,})\.gguf$/

/** llama.cpp's part name (`llama_split_path`: `<prefix>-%05d-of-%05d.gguf`), part numbers from 1. */
export function ggufSplitPartName(prefix: string, part: number, count: number): string {
  return `${prefix}-${String(part).padStart(5, '0')}-of-${String(count).padStart(5, '0')}.gguf`
}

/** The most parts a split set the app offers may have (`llama-gguf-split` writes five digits). */
export const GGUF_MAX_SPLIT_PARTS = 9999

export type GgufSplitProblem =
  /** The first part's name is not `<prefix>-00001-of-<count>.gguf` with its own `split.count`: llama-server could not find the rest. */
  | 'badName'
  /** A part `split.count` names is not beside the first. */
  | 'partMissing'
  /** A part is there but its header is not that part of this set. */
  | 'partMismatch'

/**
 * Whether a split model's first part is offered (the measured `- Split files: yes`): llama-server loads a split model from
 * its `-00001-of-0000N` part and finds the others BY NAME beside it, so every part `split.count` names must be in
 * the folder under llama.cpp's name, and each that was read must be that part of this set. `folderFiles` are the
 * folder's files; one whose header could not be read has no `facts`. Names are compared without case (Windows opens
 * them so); the first part's own suffix is matched exactly, as llama.cpp matches it.
 */
export function ggufSplitSet(
  first: GgufFolderFile,
  folderFiles: readonly { readonly fileName: string; readonly facts: GgufFileFacts | null }[]
): { readonly ok: true; readonly parts: readonly string[] } | { readonly ok: false; readonly problem: GgufSplitProblem } {
  const split = first.facts.split
  if (split === null || split.index !== 0 || split.count < 2 || split.count > GGUF_MAX_SPLIT_PARTS) {
    return { ok: false, problem: 'badName' }
  }
  const match = FIRST_PART.exec(first.fileName)
  if (match === null || Number(match[2]) !== split.count) return { ok: false, problem: 'badName' }
  const prefix = match[1]!
  const byName = new Map(folderFiles.map((file) => [file.fileName.toLowerCase(), file]))
  const parts = [first.fileName]
  for (let part = 2; part <= split.count; part += 1) {
    const expected = ggufSplitPartName(prefix, part, split.count)
    const file = byName.get(expected.toLowerCase())
    if (file === undefined) return { ok: false, problem: 'partMissing' }
    const facts = file.facts
    if (facts === null || facts.kind !== 'splitPart' || facts.split?.index !== part - 1 || facts.split.count !== split.count) {
      return { ok: false, problem: 'partMismatch' }
    }
    parts.push(file.fileName)
  }
  return { ok: true, parts }
}

// ---------------------------------------------------------------------------------------------------------------
// Launch facts for an own file

/**
 * the measured rule: `-c` = the smaller of the trained context and this, with `-ngl` left to `--fit`.
 * 32,768 kept the memory a file takes predictable (`--fit` with `-c` left out took 11.5 GB for a 2.7 GB model) and is
 * the window the legacy Qwen3.5 entries use.
 */
export const GGUF_OWN_FILE_CONTEXT_CAP = 32_768

export interface GgufOwnFileLaunch {
  /** The `-c` the app starts the file with. */
  readonly contextLength: number
  /**
   * the measured rule: a switch only when the file's own template names `enable_thinking`. On sends
   * `chat_template_kwargs: { enable_thinking: true }`, off `{ enable_thinking: false }` with `reasoning_budget: 0`, and
   * the kwarg goes on EVERY request to such a file, off included, because llama-server thinks by default where the
   * template allows it. Its words promise "thinking allowed", not "thinking".
   */
  readonly thinkingSwitch: boolean
}

/** The launch facts of a language model (`kind` `model`); null for any other kind. */
export function ggufOwnFileLaunch(facts: GgufFileFacts): GgufOwnFileLaunch | null {
  if (facts.kind !== 'model' || facts.contextLength === null || facts.contextLength <= 0) return null
  return {
    contextLength: Math.min(facts.contextLength, GGUF_OWN_FILE_CONTEXT_CAP),
    thinkingSwitch: facts.chatTemplate?.namesEnableThinking === true
  }
}

// ---------------------------------------------------------------------------------------------------------------
// A folder as a whole

export type GgufNotOffered =
  | { readonly offered: false; readonly reason: 'unreadable'; readonly refusal: GgufHeaderRefusal }
  | { readonly offered: false; readonly reason: Exclude<GgufFileKind, 'model'> }
  | { readonly offered: false; readonly reason: 'split'; readonly problem: GgufSplitProblem }

export interface GgufOffered {
  readonly offered: true
  readonly facts: GgufFileFacts
  readonly launch: GgufOwnFileLaunch
  /** The projector's file name in the same folder, or null (text-only). */
  readonly projector: string | null
  readonly pairing: GgufPairing['reason']
  /** Every file the model loads from: itself, or a split set's parts in order (the first is `-m`). */
  readonly parts: readonly string[]
}

export type GgufFolderPlan = ReadonlyMap<string, GgufOffered | GgufNotOffered>

/**
 * One file of a folder as `planGgufFolderFacts` takes it: its classification (`classifyGguf`), or the reader's refusal.
 * the list keeps this, not the header, for every file it has read, so a refresh plans a folder again with
 * no file read twice and no header held in memory.
 */
export type GgufFolderEntry =
  | { readonly fileName: string; readonly facts: GgufFileFacts }
  | { readonly fileName: string; readonly refusal: GgufHeaderRefusal }

/** `planGgufFolder` over files already classified (or refused): the same plan, by the same rules. */
export function planGgufFolderFacts(entries: readonly GgufFolderEntry[]): GgufFolderPlan {
  const read = entries.map((entry) => ({
    fileName: entry.fileName,
    facts: 'facts' in entry ? entry.facts : null
  }))
  const known = read.filter((file): file is GgufFolderFile => file.facts !== null)
  const pairings = pairGgufProjectors(known)
  const plan = new Map<string, GgufOffered | GgufNotOffered>()
  for (const entry of entries) {
    if (!('facts' in entry)) {
      plan.set(entry.fileName, { offered: false, reason: 'unreadable', refusal: entry.refusal })
      continue
    }
    const { facts } = entry
    const file: GgufFolderFile = { fileName: entry.fileName, facts }
    const launch = ggufOwnFileLaunch(facts)
    if (facts.kind !== 'model' || launch === null) {
      plan.set(entry.fileName, { offered: false, reason: facts.kind === 'model' ? 'other' : facts.kind })
      continue
    }
    let parts: readonly string[] = [entry.fileName]
    if (facts.split !== null) {
      const set = ggufSplitSet(file, read)
      if (!set.ok) {
        plan.set(entry.fileName, { offered: false, reason: 'split', problem: set.problem })
        continue
      }
      parts = set.parts
    }
    const pairing = pairings.get(entry.fileName) ?? { projector: null, reason: 'none' as const }
    plan.set(entry.fileName, {
      offered: true,
      facts,
      launch,
      projector: pairing.projector,
      pairing: pairing.reason,
      parts
    })
  }
  return plan
}
