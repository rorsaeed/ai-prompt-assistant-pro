import { z } from 'zod'
import { GGUF_MAX_SPLIT_PARTS, ggufPlainText, ggufSplitPartName } from './gguf-models'
import {
  HUGGING_FACE_REPOSITORY,
  HUGGING_FACE_REVISION,
  localEnhancerCatalogFileSchema,
  type LocalEnhancerCatalogFile
} from './local-enhancer-catalog'
import { WINDOWS_DEVICE_NAME } from './windows-names'

/**
 * What the app makes of a Hugging Face repository of GGUF files: the words a search sends, which repositories
 * are no language model, the models a repository's file list holds, a rough guess at how one sits on the graphics card,
 * and the record of a choice. Pure: no Node, no network. MAIN alone reads Hugging Face (`src/main/hugging-face/`).
 *
 * Measured in the measurements's NAME is only a hint, here and
 * everywhere: what a file is, is its header's to say (`classifyGguf`), which MAIN reads before a download starts and
 * again from the disk once it ended. Every name is third-party text, made plain with `ggufPlainText` before it is shown.
 */

// ── The search ───────────────────────────────────────────────

/** The longest search the app sends. */
export const HUB_QUERY_MAX_CHARS = 200

/** How the results are ordered, by the names the app uses. */
export const HUB_SORTS = ['downloads', 'trending', 'updated'] as const
export type HubSort = (typeof HUB_SORTS)[number]

/** Hugging Face's own hosts, as a pasted link names them. */
const HUB_LINK = /^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/(?:models\/)?([^/\s?#]+\/[^/\s?#]+)/iu

/**
 * The words a search sends: what was typed, in one line and cut to `HUB_QUERY_MAX_CHARS`; a pasted link to a repository
 * becomes that repository's `owner/name`, which the search finds by itself. Null when nothing is left to look for.
 */
export function hubQueryWords(typed: string): string | null {
  const plain = ggufPlainText(typed, HUB_QUERY_MAX_CHARS)
  const linked = HUB_LINK.exec(plain)?.[1]
  const words = linked !== undefined && HUGGING_FACE_REPOSITORY.test(linked) ? linked : plain
  return words.length === 0 ? null : words
}

/**
 * What a repository is for, when Hugging Face says it (`pipeline_tag`) and it is nothing the app can chat with: images,
 * video, speech, sound, 3D, embeddings and classifiers. A repository with no tag is no reason to hide it: several of the
 * most downloaded language models have none.
 */
const HUB_OTHER_PURPOSES: ReadonlySet<string> = new Set([
  'text-to-image',
  'image-to-image',
  'image-text-to-image',
  'unconditional-image-generation',
  'text-to-video',
  'image-to-video',
  'image-text-to-video',
  'video-to-video',
  'text-to-speech',
  'text-to-audio',
  'audio-to-audio',
  'automatic-speech-recognition',
  'audio-classification',
  'voice-activity-detection',
  'text-to-3d',
  'image-to-3d',
  'feature-extraction',
  'image-feature-extraction',
  'sentence-similarity',
  'text-ranking',
  'text-classification',
  'token-classification',
  'zero-shot-classification',
  'zero-shot-image-classification',
  'image-classification',
  'image-segmentation',
  'object-detection',
  'zero-shot-object-detection',
  'depth-estimation',
  'mask-generation',
  'keypoint-detection',
  'time-series-forecasting',
  'tabular-classification',
  'tabular-regression',
  'robotics'
])

export function hubIsOtherPurpose(pipelineTag: string | null | undefined): boolean {
  return typeof pipelineTag === 'string' && HUB_OTHER_PURPOSES.has(pipelineTag)
}

/** The licence a repository's tags name (`license:apache-2.0`), as plain text; null when none does. */
export function hubLicence(tags: readonly string[]): string | null {
  const tag = tags.find((one) => one.startsWith('license:'))
  const name = tag === undefined ? '' : ggufPlainText(tag.slice('license:'.length), 60)
  return name.length === 0 ? null : name
}

// ── A repository's files ─────────────────────────────────────

/** One file of a repository at one commit, as Hugging Face lists it. */
export interface HubFile {
  /** Its path in the repository. */
  readonly path: string
  readonly size: number
  /** The sha256 Hugging Face declares (`lfs.sha256`), lower-case hex; null when it declares none. */
  readonly sha256: string | null
}

/** A file the app may download: declared, checked against the catalogue's own rules for a path and a name. */
export interface HubPinnedFile {
  readonly path: string
  /** Its name on this computer: the last part of its path, kept as it is (llama.cpp finds split parts by name). */
  readonly name: string
  readonly size: number
  readonly sha256: string
}

/** One model a repository offers: one file, or every part of a split one, in order. */
export interface HubChoice {
  /** The path of the file llama-server is given (a split model's first part): what tells the choices apart. */
  readonly path: string
  /** Its name without the ending and the part's number, as plain text. */
  readonly name: string
  /** The quantisation its name states (`Q4_K_M`), as written; null when the name states none the app can read. */
  readonly quantisation: string | null
  readonly files: readonly HubPinnedFile[]
  readonly bytes: number
}

export interface HubRepositoryPlan {
  /** Smallest first. */
  readonly choices: readonly HubChoice[]
  /** The projectors (what lets a model see), by their names. Which one fits is their headers' to say. */
  readonly projectors: readonly HubPinnedFile[]
  /** GGUF files left out because the app could not check or keep them: no sha256, parts missing, a name it cannot keep. */
  readonly leftOut: number
}

const SPLIT_PART = /^(.+)-(\d{5})-of-(\d{5})\.gguf$/iu
/** The most parts of a split model the app downloads. */
export const HUB_MAX_PARTS = 200

/** Folders and names of files that go beside a model and are none: drafts, importance matrices, adapters. */
const SIDE_FOLDER = /^(?:mtp|drafts?|dflash\d*|eagle\d*|loras?|imatrix)$/iu
const SIDE_NAME = /^(?:mtp|draft|dflash\d*)[-_.]|[-_.]draft(?:[-_.]|$)|[-_.]lora$/iu
/** An importance matrix, unless the name also states a quantisation: some models say that they were made with one. */
const MATRIX_NAME = /(?:^|[-_.])imatrix(?:[-_.]|$)/iu

function fileName(path: string): string {
  return path.slice(path.lastIndexOf('/') + 1)
}

function isSideFile(path: string): boolean {
  const segments = path.split('/')
  const stem = (segments.pop() ?? '').replace(/\.gguf$/iu, '')
  if (segments.some((segment) => SIDE_FOLDER.test(segment)) || SIDE_NAME.test(stem)) return true
  return MATRIX_NAME.test(stem) && hubQuantisation(stem) === null
}

const QUANTISATION =
  /(?:^|[-_.])((?:UD-)?(?:(?:IQ|TQ|PQ|Q)\d{1,2}(?:_[A-Za-z0-9]+)*|(?:BF|FP|F)(?:16|32)|(?:MXFP|NVFP)\d))(?=[-.]|$)/giu

export const HUB_QUANTISATION_MAX_CHARS = 40

/** The quantisation a file's name states last (`Qwen3-8B.i1-Q4_K_M` → `Q4_K_M`), as written; null when it states none. */
export function hubQuantisation(stem: string): string | null {
  let last: string | null = null
  for (const match of stem.matchAll(QUANTISATION)) last = match[1] ?? last
  return last !== null && last.length <= HUB_QUANTISATION_MAX_CHARS ? last : null
}

/** Any 40-hex commit does here: the rules asked are the path's, the name's, the size's and the sha256's. */
const ANY_REVISION = '0'.repeat(40)

/** The file as the app would pin it, or null when the catalogue's rules refuse it or it declares no sha256. */
function pinned(file: HubFile): HubPinnedFile | null {
  if (file.sha256 === null) return null
  const name = fileName(file.path)
  if (WINDOWS_DEVICE_NAME.test(name)) return null
  const parsed = localEnhancerCatalogFileSchema.safeParse({
    role: 'model',
    repository: 'a/a',
    revision: ANY_REVISION,
    path: file.path,
    name,
    size: file.size,
    sha256: file.sha256.toLowerCase()
  })
  return parsed.success ? { path: file.path, name, size: file.size, sha256: parsed.data.sha256 } : null
}

/**
 * The models of a repository's file list. A file is told by its name alone, so this only sorts: a projector says
 * `mmproj`, a draft, an importance matrix or an adapter is no choice, a split model is offered once, when every part
 * is listed, and any other `.gguf` is a choice, whatever its quantisation is called.
 */
export function planHubRepository(files: readonly HubFile[]): HubRepositoryPlan {
  const projectors: HubPinnedFile[] = []
  const choices: HubChoice[] = []
  const splits = new Map<string, { prefix: string; count: number; stem: string; parts: Map<number, HubFile> }>()
  let leftOut = 0
  for (const file of files) {
    if (!file.path.toLowerCase().endsWith('.gguf')) continue
    const name = fileName(file.path)
    if (/mmproj/iu.test(name)) {
      const projector = pinned(file)
      if (projector === null) leftOut += 1
      else projectors.push(projector)
      continue
    }
    if (isSideFile(file.path)) continue
    const part = SPLIT_PART.exec(name)
    if (part !== null) {
      const folder = file.path.slice(0, file.path.length - name.length)
      const stem = part[1] ?? ''
      const count = Number(part[3])
      const key = `${folder}${stem}/${count}`
      const set = splits.get(key) ?? { prefix: `${folder}${stem}`, count, stem, parts: new Map<number, HubFile>() }
      set.parts.set(Number(part[2]), file)
      splits.set(key, set)
      continue
    }
    const one = pinned(file)
    if (one === null) {
      leftOut += 1
      continue
    }
    const stem = name.replace(/\.gguf$/iu, '')
    choices.push({ path: one.path, name: ggufPlainText(stem), quantisation: hubQuantisation(stem), files: [one], bytes: one.size })
  }
  for (const { prefix, count, stem, parts } of splits.values()) {
    const complete: HubPinnedFile[] = []
    for (let part = 1; count >= 1 && count <= Math.min(HUB_MAX_PARTS, GGUF_MAX_SPLIT_PARTS) && part <= count; part += 1) {
      const file = parts.get(part)
      const one = file === undefined || file.path !== ggufSplitPartName(prefix, part, count) ? null : pinned(file)
      if (one !== null) complete.push(one)
    }
    const first = complete[0]
    if (first === undefined || complete.length !== count || parts.size !== count) {
      leftOut += parts.size
      continue
    }
    choices.push({
      path: first.path,
      name: ggufPlainText(stem),
      quantisation: hubQuantisation(stem),
      files: complete,
      bytes: complete.reduce((sum, file) => sum + file.size, 0)
    })
  }
  const byPath = (a: { path: string }, b: { path: string }): number => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0)
  choices.sort((a, b) => a.bytes - b.bytes || byPath(a, b))
  projectors.sort(byPath)
  return { choices, projectors, leftOut }
}

/**
 * The projector a model of the repository most likely comes with, to add its size before its header is read: the
 * pairing prefers a 16-bit one, and otherwise takes the first.
 */
export function hubLikelyProjector(projectors: readonly HubPinnedFile[]): HubPinnedFile | null {
  return projectors.find((one) => /f16/iu.test(one.name)) ?? projectors[0] ?? null
}

// ── The graphics card ────────────────────────────────────────

const GIB = 1024 ** 3

/**
 * What a model took on the card beyond its files at the context the app starts such a model with (32,768 tokens or
 * less), measured on four models: 1.7 to 5.1 GiB. The context's cost differs three times
 * between families, so the guess is a range, and always called an estimate.
 */
export const HUB_CARD_EXTRA_BYTES = { least: 2 * GIB, most: 5 * GIB } as const

/**
 * - `fits`: even the high estimate is within the card's memory; `tight`: only the low one is;
 * - `larger`: neither, so llama.cpp keeps a part in the computer's memory: it runs, slower (never "cannot run");
 * - `processor`: llama.cpp runs on the processor here; `unknown`: the card's memory could not be read.
 */
export const HUB_CARD_FITS = ['fits', 'tight', 'larger', 'processor', 'unknown'] as const
export type HubCardFit = (typeof HUB_CARD_FITS)[number]

export function hubCardFit(bytes: number, card: { readonly processor: boolean; readonly bytes: number | null }): HubCardFit {
  if (card.processor) return 'processor'
  if (card.bytes === null || card.bytes <= 0) return 'unknown'
  if (bytes + HUB_CARD_EXTRA_BYTES.most <= card.bytes) return 'fits'
  return bytes + HUB_CARD_EXTRA_BYTES.least <= card.bytes ? 'tight' : 'larger'
}

// ── The record of a choice ───────────────────────────────────

/** The record's file, in the choice's own folder. */
export const HUB_RECORD_FILE = 'apa-download.json'
export const HUB_RECORD_SCHEMA = 1
/** The largest record the app reads. */
export const HUB_RECORD_MAX_BYTES = 256 * 1024

/** Text as the app writes it down: already plain, so a name read back never carries a line break or a hidden mark. */
const plain = (max: number) => z.string().min(1).max(max).refine((text) => text === ggufPlainText(text, max), 'not plain text')

const hubRecordFileSchema = z.object({
  role: z.enum(['model', 'mmproj']),
  path: z.string(),
  name: z.string(),
  size: z.number(),
  sha256: z.string()
})

/**
 * What the app wrote down when the user chose a model on Hugging Face, before its first byte: the repository, the
 * commit and every file with its size and sha256. It is what a download is held to, now and when it is resumed, and
 * what says a file in that folder is the app's to delete. Read back, it is held to the same rules as a catalogue's
 * file, and to its folder (`hubRecordFolder` in MAIN).
 */
export const hubRecordSchema = z
  .object({
    schema: z.literal(HUB_RECORD_SCHEMA),
    repository: z.string().regex(HUGGING_FACE_REPOSITORY),
    revision: z.string().regex(HUGGING_FACE_REVISION),
    /** The choice's name and quantisation, as its file's name states them. */
    name: plain(200),
    quantisation: plain(HUB_QUANTISATION_MAX_CHARS).nullable(),
    licence: plain(60).nullable(),
    /** The model's file or its parts in order, then its projector when it has one. */
    files: z.array(hubRecordFileSchema).min(1).max(HUB_MAX_PARTS + 1)
  })
  .superRefine((record, context) => {
    const issue = (message: string): void => context.addIssue({ code: 'custom', path: ['files'], message })
    const names = new Set<string>()
    for (const file of record.files) {
      const parsed = localEnhancerCatalogFileSchema.safeParse({ ...file, repository: record.repository, revision: record.revision })
      if (!parsed.success) issue(`${file.name}: not a file the app keeps`)
      if (file.name !== fileName(file.path)) issue(`${file.name}: not its own name`)
      const key = file.name.toLowerCase()
      if (names.has(key)) issue(`${file.name} twice`)
      names.add(key)
    }
    const models = record.files.filter((file) => file.role === 'model')
    if (models.length === 0 || record.files[0]?.role !== 'model') issue('no model')
    if (record.files.length - models.length > 1) issue('more than one projector')
    if (models.length > 1) {
      const stem = SPLIT_PART.exec(models[0]?.name ?? '')?.[1]
      if (stem === undefined || models.some((file, at) => file.name !== ggufSplitPartName(stem, at + 1, models.length))) issue('not the parts of one model')
    }
  })
export type HubRecord = z.infer<typeof hubRecordSchema>

/** A record's text as the app reads it back, or null when it is not one. */
export function parseHubRecord(text: string): HubRecord | null {
  if (text.length > HUB_RECORD_MAX_BYTES) return null
  try {
    const parsed = hubRecordSchema.safeParse(JSON.parse(text) as unknown)
    return parsed.success ? parsed.data : null
  } catch {
    return null
  }
}

/** A record's file with its repository and commit, as the downloads take it (`huggingFaceFileUrl`). */
export function hubRecordPin(record: HubRecord, file: HubRecord['files'][number]): LocalEnhancerCatalogFile {
  return { ...file, repository: record.repository, revision: record.revision }
}
