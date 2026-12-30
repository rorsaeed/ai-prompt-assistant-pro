import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http'
import type { Socket } from 'node:net'
import { basename, dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { listenOnFetchablePort } from '../../../src/main/fetchable-port'
import { makeZip } from '../make-zip'

/**
 * A stand-in for llama.cpp's llama-server and for every host Built-in AI · Text's runtime reads: one
 * loopback origin a test hands the app as `APA_LLAMA_FAKE_ORIGIN` (unit tests pass the runtime an isolation policy
 * naming `url`). Under it the runtime starts no process and fetches nothing from GitHub or Hugging Face.
 *
 * **Replayed, measured** (never edited, read where they are):
 * - the measured launch recordings in this folder (`FAKE_LLAMA_RECORDINGS`): `GET /props` and `GET /v1/models` as recorded,
 *   and the answers of `POST /v1/chat/completions` — text, a picture, thinking on, off and unset — chosen by the
 *   request's shape (a picture, `chat_template_kwargs.enable_thinking`, the question when it is a recorded one).
 * - The over-window refusal, `exceed_context_size_error`, from `context-window.json`
 *   (recorded from b12921), with the request's estimate and the window put in its numbers.
 * - A server error, `refusals.json`'s `own-embedding-as-model` answer (`server_error`, 500).
 * - llama.cpp's GitHub releases (`release-list.json`): the 30 tags listed and the release of a tag, at the GitHub API's
 *   own paths.
 * - the measurements saw no `GET /health` (the app polls `/v1/models`), so the fake serves none.
 *
 * **Derived, not measured** (the recordings are cut: an answer is its text, a long one its opening, a reasoning its
 * opening): the `chat.completion` envelope around a recorded answer (`choices[0].message.content` and
 * `reasoning_content`, `usage`, `timings`, `model`, `system_fingerprint`), in the shape of not-streamed
 * recording; the streamed answer (`stream: true`), in the shape of streamed one (deltas, then a finish chunk
 * with `timings`, then `[DONE]`); `/props`' `n_ctx` and `modalities`, `model_path` and `/v1/models`' paths and window,
 * followed from the launch (`-c`, `--mmproj`, `-m`), as llama-server reports them; the archives (small real zips
 * holding a stub `llama-server.exe`, so their sizes and digests in the listing are theirs, not the recorded ones); the
 * published catalogue and Hugging Face's `<repository>/resolve/<revision>/<path>` files, whatever a test gives it; its
 * API's search and repositories, in the shape of `hugging-face-search.json`, over a test's own repositories.
 *
 * **Assumed**: a picture sent to a server with no projector is refused in llama.cpp's words for it
 * (`FAKE_LLAMA_NO_VISION_ERROR`, not measured).
 *
 * **The key** (; measured on b12921 and b13677,: every llama-server path
 * is refused with llama.cpp's 401 (`FAKE_LLAMA_KEY_ERROR`) unless the request carries the key as
 * `Authorization: Bearer <key>` or `X-Api-Key`. The key is the last launch's, told beside its argument vector, and a
 * launch that names no `--api-key-file` or tells no key is answered by a server nothing gets past; one that serves
 * with no launch (`serving`) takes `FAKE_LLAMA_API_KEY`. Refusals are counted (`refused`).
 *
 * **The launch** (`LLAMA_FAKE_LAUNCH_PATH` in `src/main/local-enhancer-isolation.ts`, written here too so a
 * Playwright spec can load the fake without MAIN; `local-enhancer-fake-llama.test.ts` holds the two equal): the
 * runtime tells the fake the argument vector llama-server would have been given, and from then on the fake answers
 * as that server; told it stopped, it answers nothing (every connection to a llama-server path is dropped), as a port
 * nothing listens on. A test may also say it serves from the start (`serving`).
 */

const HERE = dirname(fileURLToPath(import.meta.url))

/** Where the runtime tells the fake its launch: `LLAMA_FAKE_LAUNCH_PATH`. */
export const FAKE_LLAMA_LAUNCH_PATH = '/__apa/launch'
/** Where the runtime tells the fake it stopped: `LLAMA_FAKE_STOP_PATH`. */
export const FAKE_LLAMA_STOP_PATH = '/__apa/stop'
/** github.com's path for llama.cpp's release archives: `LLAMA_FAKE_RELEASES_PATH`. */
export const FAKE_LLAMA_RELEASES_PATH = '/ggml-org/llama.cpp/releases/download'

/** The key of a fake that serves with no launch (`serving`). */
export const FAKE_LLAMA_API_KEY = 'fake-llama-key-with-no-launch'

/** llama.cpp's refusal of a request without its key (measured on b12921 and b13677,. */
export const FAKE_LLAMA_KEY_ERROR = {
  error: { message: 'Invalid API Key', type: 'authentication_error', code: 401 }
}

/** the measured launch recordings, by the name a test picks one with. */
export const FAKE_LLAMA_RECORDINGS = {
  'qwen35-4b': 'qwen35-4b-vision-thinking.json',
  'gemma4-26b': 'gemma4-26b-vision-thinking.json',
  'own-gemma4-text': 'own-gemma4-moe-text-only.json',
  'own-gemma3-vision': 'own-gemma3-vision-no-thinking.json',
  'qwen38-27b': 'candidate-qwen38-27b-thinking-effort.json'
} as const

export type FakeLlamaModel = keyof typeof FAKE_LLAMA_RECORDINGS

export interface FakeLlamaModalities {
  readonly vision: boolean
  readonly video: boolean
  readonly audio: boolean
}

/** What a test can make fail, each on its own. */
export const FAKE_LLAMA_FAILURE_TARGETS = [
  'launch',
  'models',
  'props',
  'chat',
  'releases',
  'archive',
  'file',
  'hub'
] as const
export type FakeLlamaFailureTarget = (typeof FAKE_LLAMA_FAILURE_TARGETS)[number]

/**
 * - `exit`: a launch refused as a server that exits while starting (code 1);
 * - `error`: llama-server's recorded 500 (`server_error`), or a host's 500;
 * - `drop`: the connection closed with no answer;
 * - `not-found`: a host's 404;
 * - `short`: a file or an archive ending halfway, its full length announced;
 * - `over-window`: a chat answered with the over-window refusal whatever its size;
 * - `mmproj` (launch only): a launch that names a projector refused as one that exits while starting
 *   (llama-server refusing a projector that does not fit its model), one without it served; both are recorded;
 * - `too-many` (`hub` only): Hugging Face's 429. **Assumed**: its budget headers are measured, its refusal is not;
 * - `large` (`hub` only): an answer far past what the app reads.
 */
export type FakeLlamaFailure = 'exit' | 'error' | 'drop' | 'not-found' | 'short' | 'over-window' | 'mmproj' | 'too-many' | 'large'

/** A file the fake serves at Hugging Face's `/<repository>/resolve/<revision>/<path>`. */
export interface FakeLlamaFile {
  readonly repository: string
  readonly revision: string
  readonly path: string
  readonly body: Buffer
}

/**
 * a repository the fake's Hugging Face API offers, in the shape measured (`hugging-face-search.json`). Its files
 * are the served files (`files`) at its name and revision, with their real sizes and sha256, unless `siblings` says else.
 */
export interface FakeHubRepository {
  readonly id: string
  /** The commit it stands at (`sha`). */
  readonly revision: string
  readonly downloads?: number
  readonly likes?: number
  readonly lastModified?: string
  readonly pipelineTag?: string
  readonly tags?: readonly string[]
  readonly gated?: false | 'auto' | 'manual'
  /** Files Hugging Face's scan marks. */
  readonly unsafe?: readonly string[]
  /** What it lists instead of its served files: a file with no sha256, a size that is not the file's. */
  readonly siblings?: readonly { readonly rfilename: string; readonly size: number; readonly sha256: string | null }[]
  /** Its old names: the API redirects them here. */
  readonly formerly?: readonly string[]
}

export interface FakeLlamaServedFile extends FakeLlamaFile {
  readonly size: number
  /** Lowercase hex. */
  readonly sha256: string
}

export interface FakeLlamaAsset {
  readonly name: string
  readonly body: Buffer
  readonly size: number
  /** `sha256:<hex>`, as GitHub lists it. */
  readonly digest: string
}

export interface FakeLlamaOptions {
  /** Which recording it answers as; `qwen35-4b` by default. */
  readonly model?: FakeLlamaModel
  /** Whether it answers as a started server before any launch; false by default (a server starts when the app starts it). */
  readonly serving?: boolean
  /** `/props`' and `/v1/models`' window; null (default) follows the launch's `-c`, else the recording's. */
  readonly nCtx?: number | null
  /** `/props`' modalities; null (default) follows the launch (`--mmproj` or none), else the recording's. */
  readonly modalities?: FakeLlamaModalities | null
  /** Every chat is answered with this text instead of the recording's (its reasoning and numbers stay). */
  readonly answer?: string | null
  /**
   * the tool calls a streamed chat that offers tools makes, one a request, before it answers: the number of tool
   * results since the user's message says how far it has got. OpenAI's shape, as the agent's other scripted leads send it, not a recording.
   */
  readonly toolCalls?: readonly { readonly name: string; readonly arguments: unknown }[]
  /** Refuse a chat whose estimate (a token for 4 characters of its messages) is over the window. Off by default. */
  readonly windowCheck?: boolean
  /** The tags the release list holds, newest first; the recorded 30 by default. */
  readonly releases?: readonly string[]
  /** Hugging Face's files it serves. */
  readonly files?: readonly FakeLlamaFile[]
  /** the repositories its Hugging Face API finds; none by default. */
  readonly repositories?: readonly FakeHubRepository[]
  /** What fails, and how. */
  readonly fail?: Partial<Record<FakeLlamaFailureTarget, FakeLlamaFailure>>
  /** Milliseconds between 64 KiB chunks of a served file or archive, so a test can cancel one in flight. */
  readonly chunkDelayMs?: number
}

export interface FakeLlamaRequest {
  readonly method: string
  /** With its query. */
  readonly path: string
  readonly headers: Readonly<Record<string, string>>
  readonly body: string
}

/** A launch the runtime told the fake: llama-server's build and the argument vector it would have been given. */
export interface FakeLlamaLaunch {
  readonly build: string
  /** The backend the runtime runs, `''` when it named none. */
  readonly backend: string
  readonly args: readonly string[]
}

export interface FakeLlama {
  /** The origin, `http://127.0.0.1:<port>`. */
  readonly url: string
  /** Every request, in order. */
  readonly requests: readonly FakeLlamaRequest[]
  /** Every launch the runtime told it, in order. */
  readonly launches: readonly FakeLlamaLaunch[]
  /** How many times the runtime told it the server stopped. */
  readonly stops: number
  /** Whether it answers as a started server now. */
  readonly serving: boolean
  /** The key it takes now: the last launch's, or `FAKE_LLAMA_API_KEY` before any; null when it takes none. */
  readonly apiKey: string | null
  /** The llama-server requests it refused for want of its key, as `<method> <path>`, in order. */
  readonly refused: readonly string[]
  /** The last `POST /v1/chat/completions` body, parsed; null before any. */
  lastChat(): Record<string, unknown> | null
  lastRequest(): FakeLlamaRequest | null
  /** Changes what it answers from now on. */
  set(options: Partial<FakeLlamaOptions>): void
  /** A release archive as served (its size and digest are the listing's). */
  asset(tag: string, name: string): FakeLlamaAsset | null
  /** A Hugging Face file as served. */
  file(repository: string, revision: string, path: string): FakeLlamaServedFile | null
  close(): Promise<void>
}

// ── The recordings ───────────────────────────────────────

interface RecordedExchange {
  readonly name: string
  readonly request: { readonly method: string; readonly path: string; readonly body?: Record<string, unknown> }
  readonly response: Record<string, unknown>
}

interface LaunchRecording {
  readonly server: { readonly launch: readonly string[] }
  readonly recordings: readonly RecordedExchange[]
}

const recordingCache = new Map<FakeLlamaModel, LaunchRecording>()

/** One of the measured launch recordings, as measured. */
export function readFakeLlamaRecording(model: FakeLlamaModel): LaunchRecording {
  const cached = recordingCache.get(model)
  if (cached !== undefined) return cached
  const recording = JSON.parse(readFileSync(join(HERE, FAKE_LLAMA_RECORDINGS[model]), 'utf8')) as LaunchRecording
  recordingCache.set(model, recording)
  return recording
}

function exchange(recording: LaunchRecording, name: string): RecordedExchange | null {
  return recording.recordings.find((item) => item.name === name) ?? null
}

interface ReleaseRecording {
  readonly listing: readonly { readonly tag: string; readonly draft: boolean; readonly prerelease: boolean }[]
  readonly newest: { readonly tag: string; readonly assets: readonly { readonly name: string }[] }
  readonly installed: { readonly tag: string; readonly assets: readonly { readonly name: string }[] }
  readonly versions: readonly { readonly tag: string; readonly output: readonly string[] }[]
}

let releaseCache: ReleaseRecording | null = null
function releaseRecording(): ReleaseRecording {
  releaseCache ??= JSON.parse(readFileSync(join(HERE, 'release-list.json'), 'utf8')) as ReleaseRecording
  return releaseCache
}

/** The recorded tags of the release list, newest first. */
export function fakeLlamaRecordedTags(): string[] {
  return releaseRecording().listing.map((item) => item.tag)
}

/** over-window refusal (b12921), measured: `{ error: { code, message, type, n_prompt_tokens, n_ctx } }`. */
function overWindowRecording(): { readonly streamed: Record<string, unknown>; readonly whole: Record<string, unknown> } {
  const file = JSON.parse(
    readFileSync(join(HERE, 'context-window.json'), 'utf8')
  ) as { recordings: RecordedExchange[] }
  const pick = (name: string): Record<string, unknown> =>
    (file.recordings.find((item) => item.name === name)?.response['body'] ?? {}) as Record<string, unknown>
  return { streamed: pick('over-window-single-streamed'), whole: pick('over-window-single-not-streamed') }
}

/** `refusals.json`'s recorded 500: an embedding model asked to chat. */
function serverErrorRecording(): Record<string, unknown> {
  const file = JSON.parse(readFileSync(join(HERE, 'refusals.json'), 'utf8')) as {
    cases: { label: string; exchanges?: { error?: Record<string, unknown> }[] }[]
  }
  const error = file.cases.find((item) => item.label === 'own-embedding-as-model')?.exchanges?.[0]?.error
  return { error: error ?? { code: 500, message: 'server error', type: 'server_error' } }
}

/** Assumed (not measured): llama.cpp's refusal of a picture sent to a server with no projector. */
export const FAKE_LLAMA_NO_VISION_ERROR = {
  error: {
    code: 500,
    message: 'image input is not supported - hint: if this is unexpected, you may need to provide the mmproj',
    type: 'server_error'
  }
}

/** A recorded text cut to `<N chars sha256:…; starts "…">` is its opening; any other text is itself. */
function uncut(text: unknown): string {
  if (typeof text !== 'string') return ''
  const cut = /^<\d+ chars sha256:[0-9a-f]+; starts "([\s\S]*)">$/u.exec(text)
  if (cut === null) return text
  const inner = cut[1] ?? ''
  try {
    return JSON.parse(`"${inner}"`) as string
  } catch {
    return inner
  }
}

// ── Synthetic bytes ──────────────────────────────────────

/** Deterministic bytes of `size`, from a seed: a model file's stand-in. */
function seededBytes(seed: string, size: number): Buffer {
  const out = Buffer.alloc(size)
  let block = createHash('sha256').update(seed).digest()
  for (let offset = 0; offset < size; offset += block.length) {
    block.copy(out, offset, 0, Math.min(block.length, size - offset))
    block = createHash('sha256').update(block).digest()
  }
  return out
}

/** A Hugging Face file for the fake to serve: `size` deterministic bytes (4 KiB by default). */
export function fakeLlamaFile(repository: string, revision: string, path: string, size = 4096): FakeLlamaFile {
  return { repository, revision, path, body: seededBytes(`${repository}@${revision}/${path}`, size) }
}

function sha256(body: Buffer): string {
  return createHash('sha256').update(body).digest('hex')
}

/** The archive names a tag's release holds: recorded for b13677 and b12921, the newest's pattern for the others. */
function releaseAssetNames(tag: string): string[] {
  const recording = releaseRecording()
  if (tag === recording.newest.tag) return recording.newest.assets.map((asset) => asset.name)
  if (tag === recording.installed.tag) return recording.installed.assets.map((asset) => asset.name)
  return recording.newest.assets.map((asset) => asset.name.replace(recording.newest.tag, tag))
}

/** A small real zip standing for an archive: a stub `llama-server.exe` (or the CUDA runtime's DLL) and a note. */
function archiveBody(tag: string, name: string): Buffer {
  const cudart = /^cudart-llama-bin-win-cuda-(\d+)/u.exec(name)
  if (cudart !== null) {
    return makeZip([{ name: `cudart64_${cudart[1] ?? '13'}.dll`, data: `fake CUDA runtime from ${name}\n` }])
  }
  return makeZip([
    { name: 'llama-server.exe', data: `fake llama-server ${tag} from ${name}: not a program\n` },
    { name: 'ggml.dll', data: `fake ggml ${tag}\n`, method: 'deflate' }
  ])
}

const assetCache = new Map<string, FakeLlamaAsset>()
function releaseAsset(tag: string, name: string): FakeLlamaAsset {
  const key = `${tag}/${name}`
  const cached = assetCache.get(key)
  if (cached !== undefined) return cached
  const body = archiveBody(tag, name)
  const asset = { name, body, size: body.length, digest: `sha256:${sha256(body)}` }
  assetCache.set(key, asset)
  return asset
}

/** The commit the recorded `--version` names for a tag (`b13677-bbc3aab97`), or null. */
function buildInfo(tag: string): string | null {
  for (const version of releaseRecording().versions) {
    if (version.tag !== tag) continue
    const commit = version.output.map((line) => /commit ([0-9a-f]+)/u.exec(line)?.[1]).find((value) => value !== undefined)
    if (commit !== undefined) return `${tag}-${commit}`
  }
  return null
}

// ── The server ───────────────────────────────────────────

interface State {
  model: FakeLlamaModel
  serving: boolean
  nCtx: number | null
  modalities: FakeLlamaModalities | null
  answer: string | null
  toolCalls: readonly { readonly name: string; readonly arguments: unknown }[]
  windowCheck: boolean
  releases: readonly string[]
  files: Map<string, FakeLlamaServedFile>
  repositories: readonly FakeHubRepository[]
  fail: Partial<Record<FakeLlamaFailureTarget, FakeLlamaFailure>>
  chunkDelayMs: number
}

function fileKey(repository: string, revision: string, path: string): string {
  return `${repository}@${revision}/${path}`
}

function servedFiles(files: readonly FakeLlamaFile[]): Map<string, FakeLlamaServedFile> {
  return new Map(
    files.map((file) => [
      fileKey(file.repository, file.revision, file.path),
      { ...file, size: file.body.length, sha256: sha256(file.body) }
    ])
  )
}

function argValue(args: readonly string[], flag: string): string | null {
  const index = args.indexOf(flag)
  return index >= 0 && index + 1 < args.length ? (args[index + 1] ?? null) : null
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

export async function startFakeLlama(options: FakeLlamaOptions = {}): Promise<FakeLlama> {
  const state: State = {
    model: options.model ?? 'qwen35-4b',
    serving: options.serving ?? false,
    nCtx: options.nCtx ?? null,
    modalities: options.modalities ?? null,
    answer: options.answer ?? null,
    toolCalls: options.toolCalls ?? [],
    windowCheck: options.windowCheck ?? false,
    releases: options.releases ?? fakeLlamaRecordedTags(),
    files: servedFiles(options.files ?? []),
    repositories: options.repositories ?? [],
    fail: { ...options.fail },
    chunkDelayMs: options.chunkDelayMs ?? 0
  }
  const requests: FakeLlamaRequest[] = []
  const launches: FakeLlamaLaunch[] = []
  const refused: string[] = []
  let apiKey: string | null = FAKE_LLAMA_API_KEY
  let stops = 0
  let lastChat: Record<string, unknown> | null = null
  let sequence = 0
  const sockets = new Set<Socket>()
  const overWindow = overWindowRecording()
  const serverError = serverErrorRecording()

  const recording = (): LaunchRecording => readFakeLlamaRecording(state.model)
  const launch = (): FakeLlamaLaunch | null => launches.at(-1) ?? null

  /** `/props`' `n_ctx`: the test's, else the launch's `-c`, else the recording's. */
  const windowSize = (): number => {
    if (state.nCtx !== null) return state.nCtx
    const fromLaunch = Number(argValue(launch()?.args ?? [], '-c') ?? Number.NaN)
    if (Number.isInteger(fromLaunch) && fromLaunch > 0) return fromLaunch
    const props = exchange(recording(), 'props')?.response['body'] as Record<string, unknown> | undefined
    const settings = props?.['default_generation_settings'] as Record<string, unknown> | undefined
    return typeof settings?.['n_ctx'] === 'number' ? settings['n_ctx'] : 4096
  }

  const recordedModalities = (): FakeLlamaModalities => {
    const props = exchange(recording(), 'props')?.response['body'] as Record<string, unknown> | undefined
    const recorded = props?.['modalities'] as Partial<FakeLlamaModalities> | undefined
    return { vision: recorded?.vision === true, video: recorded?.video === true, audio: recorded?.audio === true }
  }

  /** The test's, else the launch's (a projector given or not), else the recording's. */
  const modalities = (): FakeLlamaModalities => {
    if (state.modalities !== null) return state.modalities
    const current = launch()
    if (current === null) return recordedModalities()
    if (argValue(current.args, '--mmproj') === null) return { vision: false, video: false, audio: false }
    const recorded = recordedModalities()
    return recorded.vision ? recorded : { vision: true, video: true, audio: false }
  }

  /** The model's path as llama-server reports it: the launch's `-m`, else the recording's (redacted). */
  const modelPath = (): string => {
    const fromLaunch = argValue(launch()?.args ?? [], '-m')
    if (fromLaunch !== null) return fromLaunch
    const props = exchange(recording(), 'props')?.response['body'] as Record<string, unknown> | undefined
    return typeof props?.['model_path'] === 'string' ? props['model_path'] : 'model.gguf'
  }

  const fingerprint = (): string => {
    const fromLaunch = launch()
    const derived = fromLaunch === null ? null : buildInfo(fromLaunch.build)
    if (derived !== null) return derived
    const props = exchange(recording(), 'props')?.response['body'] as Record<string, unknown> | undefined
    return typeof props?.['build_info'] === 'string' ? props['build_info'] : 'b0-0'
  }

  const propsBody = (): Record<string, unknown> => {
    const recorded = structuredClone(exchange(recording(), 'props')?.response['body'] ?? {}) as Record<string, unknown>
    const settings = (recorded['default_generation_settings'] ?? {}) as Record<string, unknown>
    recorded['default_generation_settings'] = { ...settings, n_ctx: windowSize() }
    recorded['modalities'] = modalities()
    recorded['model_path'] = modelPath()
    recorded['model_alias'] = modelPath()
    recorded['build_info'] = fingerprint()
    return recorded
  }

  const modelsBody = (): Record<string, unknown> => {
    const recorded = structuredClone(exchange(recording(), 'v1-models')?.response['body'] ?? {}) as Record<string, unknown>
    const path = modelPath()
    const seen = modalities()
    const inputs = ['text', ...(seen.vision ? ['image'] : []), ...(seen.video ? ['video'] : []), ...(seen.audio ? ['audio'] : [])]
    const models = Array.isArray(recorded['models']) ? (recorded['models'] as Record<string, unknown>[]) : []
    recorded['models'] = models.map((item) => ({
      ...item,
      name: path,
      model: path,
      capabilities: seen.vision ? ['completion', 'multimodal'] : ['completion']
    }))
    const data = Array.isArray(recorded['data']) ? (recorded['data'] as Record<string, unknown>[]) : []
    recorded['data'] = data.map((item) => ({
      ...item,
      id: path,
      aliases: [path],
      architecture: { input_modalities: inputs, output_modalities: ['text'] },
      meta: { ...((item['meta'] ?? {}) as Record<string, unknown>), n_ctx: windowSize() }
    }))
    return recorded
  }

  const send = (res: ServerResponse, status: number, body: unknown, type = 'application/json; charset=utf-8'): void => {
    const text = typeof body === 'string' ? body : JSON.stringify(body)
    res.writeHead(status, { 'content-type': type, 'content-length': String(Buffer.byteLength(text)) })
    res.end(text)
  }

  const drop = (req: IncomingMessage): void => {
    req.socket.destroy()
  }

  /** A host's failure, when one is set for `target`; true when it answered. */
  const failed = (target: FakeLlamaFailureTarget, req: IncomingMessage, res: ServerResponse): boolean => {
    const failure = state.fail[target]
    if (failure === undefined || failure === 'short' || failure === 'over-window' || failure === 'exit') return false
    if (failure === 'drop') drop(req)
    else if (failure === 'not-found') send(res, 404, { message: 'Not Found' })
    else send(res, 500, target === 'models' || target === 'props' || target === 'chat' ? serverError : { message: 'Server Error' })
    return true
  }

  /** A file's bytes, from a `Range: bytes=N-` when asked, in chunks; cut halfway when it is to come short. */
  const serveBytes = async (
    req: IncomingMessage,
    res: ServerResponse,
    body: Buffer,
    type: string,
    short: boolean
  ): Promise<void> => {
    const range = /^bytes=(\d+)-(\d*)$/u.exec(req.headers['range'] ?? '')
    const from = range === null ? 0 : Number(range[1])
    const to = range === null || range[2] === '' ? body.length - 1 : Math.min(Number(range[2]), body.length - 1)
    if (from > body.length) {
      res.writeHead(416, { 'content-range': `bytes */${body.length}` })
      res.end()
      return
    }
    const slice = body.subarray(from, to + 1)
    res.writeHead(range === null ? 200 : 206, {
      'content-type': type,
      'content-length': String(slice.length),
      'accept-ranges': 'bytes',
      ...(range === null ? {} : { 'content-range': `bytes ${from}-${to}/${body.length}` })
    })
    const end = short ? Math.floor(slice.length / 2) : slice.length
    const step = 64 * 1024
    for (let offset = 0; offset < end; offset += step) {
      if (res.destroyed) return
      res.write(slice.subarray(offset, Math.min(end, offset + step)))
      if (state.chunkDelayMs > 0) await sleep(state.chunkDelayMs)
    }
    if (short) {
      res.socket?.destroy()
      return
    }
    res.end()
  }

  // ── Hugging Face's API ──

  const hubRow = (one: FakeHubRepository): Record<string, unknown> => ({
    id: one.id,
    downloads: one.downloads ?? 0,
    likes: one.likes ?? 0,
    lastModified: one.lastModified ?? '2026-12-01T00:00:00.000Z',
    ...(one.pipelineTag === undefined ? {} : { pipeline_tag: one.pipelineTag }),
    tags: ['gguf', ...(one.tags ?? [])],
    gated: one.gated ?? false,
    private: false,
    disabled: false
  })

  const hubDetail = (one: FakeHubRepository): Record<string, unknown> => ({
    ...hubRow(one),
    sha: one.revision,
    siblings: (
      one.siblings ??
      [...state.files.values()]
        .filter((file) => file.repository === one.id && file.revision === one.revision)
        .map((file) => ({ rfilename: file.path, size: file.size, sha256: file.sha256 }))
    ).map((file) => ({
      rfilename: file.rfilename,
      size: file.size,
      blobId: '0'.repeat(40),
      ...(file.sha256 === null ? {} : { lfs: { sha256: file.sha256, size: file.size, pointerSize: 135 } })
    })),
    securityRepoStatus: { scansDone: true, filesWithIssues: (one.unsafe ?? []).map((path) => ({ path, level: 'unsafe' })) }
  })

  const hubFailed = (req: IncomingMessage, res: ServerResponse): boolean => {
    if (state.fail.hub === 'too-many') {
      res.writeHead(429, { 'content-type': 'application/json', ratelimit: '"api";r=0;t=170', 'ratelimit-policy': '"fixed window";"api";q=500;w=300' })
      res.end(JSON.stringify({ error: 'Too Many Requests: <b>server words</b>' }))
      return true
    }
    if (state.fail.hub === 'large') {
      send(res, 200, [{ id: 'a/a', filler: 'x'.repeat(9 * 1024 * 1024) }])
      return true
    }
    return failed('hub', req, res)
  }

  /** The search: every word in the name, `gated=false` honoured, sorted, a page at a time behind an opaque cursor. */
  const answerHubSearch = (res: ServerResponse, url: URL): void => {
    const words = (url.searchParams.get('search') ?? '').toLowerCase().split(' ').filter((word) => word.length > 0)
    const sort = url.searchParams.get('sort')
    const limit = Number(url.searchParams.get('limit') ?? '20')
    const from = Number(Buffer.from(url.searchParams.get('cursor') ?? '', 'base64url').toString('utf8') || '0')
    const found = state.repositories
      .filter((one) => words.every((word) => one.id.toLowerCase().includes(word)))
      .filter((one) => url.searchParams.get('gated') !== 'false' || (one.gated ?? false) === false)
    const sorted =
      sort === 'downloads'
        ? [...found].sort((a, b) => (b.downloads ?? 0) - (a.downloads ?? 0))
        : sort === 'lastModified'
          ? [...found].sort((a, b) => (b.lastModified ?? '').localeCompare(a.lastModified ?? ''))
          : found
    if (from + limit < sorted.length) {
      const next = new URL(url)
      next.searchParams.set('cursor', Buffer.from(String(from + limit)).toString('base64url'))
      // The real host's name, as the real answer has it: the app takes the cursor and nothing else of it.
      res.setHeader('link', `<https://huggingface.co${next.pathname}${next.search}>; rel="next"`)
    }
    send(res, 200, sorted.slice(from, from + limit).map(hubRow))
  }

  const releaseJson = (tag: string, origin: string): Record<string, unknown> => {
    const listed = releaseRecording().listing.find((item) => item.tag === tag)
    return {
      tag_name: tag,
      name: tag,
      draft: listed?.draft ?? false,
      prerelease: listed?.prerelease ?? true,
      assets: releaseAssetNames(tag).map((name) => {
        const asset = releaseAsset(tag, name)
        return {
          name,
          size: asset.size,
          digest: asset.digest,
          content_type: 'application/zip',
          browser_download_url: `${origin}${FAKE_LLAMA_RELEASES_PATH}/${tag}/${encodeURIComponent(name)}`
        }
      })
    }
  }

  // ── Chat ──

  const pickExchange = (body: Record<string, unknown>): RecordedExchange | null => {
    const messages = Array.isArray(body['messages']) ? (body['messages'] as Record<string, unknown>[]) : []
    const hasImage = messages.some(
      (message) =>
        Array.isArray(message['content']) &&
        (message['content'] as Record<string, unknown>[]).some((part) => part['type'] === 'image_url')
    )
    const kwargs = body['chat_template_kwargs'] as Record<string, unknown> | undefined
    const thinking = typeof kwargs?.['enable_thinking'] === 'boolean' ? kwargs['enable_thinking'] : null
    const lastUser = [...messages].reverse().find((message) => message['role'] === 'user')
    const question = typeof lastUser?.['content'] === 'string' ? lastUser['content'] : null
    const chats = recording().recordings.filter((item) => item.request.path === '/v1/chat/completions')
    if (hasImage) return exchange(recording(), 'image')
    // A recorded question with the same switch is answered as recorded.
    const same = chats.find((item) => {
      const recorded = item.request.body ?? {}
      const recordedMessages = Array.isArray(recorded['messages']) ? (recorded['messages'] as Record<string, unknown>[]) : []
      const recordedKwargs = recorded['chat_template_kwargs'] as Record<string, unknown> | undefined
      const recordedThinking =
        typeof recordedKwargs?.['enable_thinking'] === 'boolean' ? recordedKwargs['enable_thinking'] : null
      return recordedThinking === thinking && recordedMessages.at(-1)?.['content'] === question && question !== null
    })
    if (same !== undefined) return same
    if (thinking === true) return exchange(recording(), 'thinking-on')
    if (thinking === null) return exchange(recording(), 'no-kwargs')
    return exchange(recording(), 'text')
  }

  const timings = (recorded: Record<string, unknown>): Record<string, number> => {
    const usage = (recorded['usage'] ?? {}) as Record<string, unknown>
    const details = (usage['prompt_tokens_details'] ?? {}) as Record<string, unknown>
    const shown = (recorded['timings'] ?? {}) as Record<string, unknown>
    const num = (value: unknown, fallback: number): number => (typeof value === 'number' ? value : fallback)
    const promptN = num(shown['prompt_n'], 1)
    const promptRate = num(shown['prompt_per_second'], 100)
    const predictedN = num(shown['predicted_n'], 1)
    const predictedRate = num(shown['predicted_per_second'], 100)
    return {
      cache_n: num(details['cached_tokens'], 0),
      prompt_n: promptN,
      prompt_ms: (promptN / promptRate) * 1000,
      prompt_per_token_ms: 1000 / promptRate,
      prompt_per_second: promptRate,
      predicted_n: predictedN,
      predicted_ms: (predictedN / predictedRate) * 1000,
      predicted_per_token_ms: 1000 / predictedRate,
      predicted_per_second: predictedRate
    }
  }

  const answerChat = async (res: ServerResponse, raw: string): Promise<void> => {
    let body: Record<string, unknown>
    try {
      body = JSON.parse(raw) as Record<string, unknown>
    } catch {
      send(res, 500, serverError)
      return
    }
    lastChat = body
    const streamed = body['stream'] === true
    const estimate = Math.ceil(JSON.stringify(body['messages'] ?? []).length / 4)
    const window = windowSize()
    if (state.fail.chat === 'over-window' || (state.windowCheck && estimate > window)) {
      const recorded = structuredClone(streamed ? overWindow.streamed : overWindow.whole)
      const tokens = Math.max(estimate, window + 1)
      const error = (recorded['error'] ?? {}) as Record<string, unknown>
      recorded['error'] = {
        ...error,
        message: `request (${tokens} tokens) exceeds the available context size (${window} tokens), try increasing it`,
        n_prompt_tokens: tokens,
        n_ctx: window
      }
      send(res, 400, recorded)
      return
    }
    const picked = pickExchange(body)
    const messages = Array.isArray(body['messages']) ? (body['messages'] as Record<string, unknown>[]) : []
    const wantsImage = messages.some(
      (message) =>
        Array.isArray(message['content']) &&
        (message['content'] as Record<string, unknown>[]).some((part) => part['type'] === 'image_url')
    )
    if (wantsImage && (!modalities().vision || picked === null)) {
      send(res, 500, FAKE_LLAMA_NO_VISION_ERROR)
      return
    }
    const recorded = picked?.response ?? {}
    const content = state.answer ?? uncut(recorded['answer'])
    const reasoning = uncut(recorded['reasoning'])
    const finish = typeof recorded['finish_reason'] === 'string' ? recorded['finish_reason'] : 'stop'
    const usage = (recorded['usage'] ?? {
      completion_tokens: 1,
      prompt_tokens: estimate,
      total_tokens: estimate + 1
    }) as Record<string, unknown>
    sequence += 1
    const id = `chatcmpl-fake${String(sequence).padStart(6, '0')}`
    const created = Math.floor(Date.now() / 1000)
    const common = { created, id, model: modelPath(), system_fingerprint: fingerprint() }

    if (!streamed) {
      const message: Record<string, unknown> = { role: 'assistant', content }
      if (reasoning.length > 0) message['reasoning_content'] = reasoning
      send(res, 200, {
        choices: [{ finish_reason: finish, index: 0, message }],
        ...common,
        object: 'chat.completion',
        usage,
        timings: timings(recorded)
      })
      return
    }

    res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' })
    const event = (data: unknown): void => {
      res.write(`data: ${typeof data === 'string' ? data : JSON.stringify(data)}\n\n`)
    }
    const chunk = (delta: Record<string, unknown>): void => {
      event({ choices: [{ finish_reason: null, index: 0, delta }], ...common, object: 'chat.completion.chunk' })
    }
    chunk({ role: 'assistant', content: null })
    const lastUser = messages.map((message) => message['role']).lastIndexOf('user')
    const done = messages.slice(lastUser + 1).filter((message) => message['role'] === 'tool').length
    const call = Array.isArray(body['tools']) ? state.toolCalls[done] : undefined
    if (call !== undefined) {
      const fn = { name: call.name, arguments: JSON.stringify(call.arguments) }
      chunk({ tool_calls: [{ index: 0, id: `call_${done}`, type: 'function', function: fn }] })
      event({ choices: [{ finish_reason: 'tool_calls', index: 0, delta: {} }], ...common, object: 'chat.completion.chunk' })
      event('[DONE]')
      res.end()
      return
    }
    for (const piece of pieces(reasoning)) chunk({ reasoning_content: piece })
    for (const piece of pieces(content)) chunk({ content: piece })
    event({ choices: [{ finish_reason: finish, index: 0 }], ...common, object: 'chat.completion.chunk', timings: timings(recorded) })
    event('[DONE]')
    res.end()
  }

  // ── Routing ──

  const llamaPaths = new Set(['/v1/models', '/models', '/props', '/v1/chat/completions', '/chat/completions'])

  /** llama-server's own check: its key as a bearer token, or in `X-Api-Key`. */
  const hasKey = (req: IncomingMessage): boolean =>
    apiKey !== null && (req.headers.authorization === `Bearer ${apiKey}` || req.headers['x-api-key'] === apiKey)

  const route = async (req: IncomingMessage, res: ServerResponse, raw: string): Promise<void> => {
    const method = req.method ?? 'GET'
    const url = new URL(req.url ?? '/', 'http://fake.invalid')
    const path = url.pathname
    const origin = `http://${req.headers.host ?? '127.0.0.1'}`

    if (path === FAKE_LLAMA_LAUNCH_PATH && method === 'POST') {
      if (state.fail.launch === 'exit' || state.fail.launch === 'error') {
        send(res, 500, { code: 1 })
        return
      }
      if (state.fail.launch === 'drop') {
        drop(req)
        return
      }
      let told: { build?: unknown; backend?: unknown; args?: unknown; apiKey?: unknown } = {}
      try {
        told = JSON.parse(raw) as typeof told
      } catch {
        // An empty launch is still a launch.
      }
      const launch = {
        build: typeof told.build === 'string' ? told.build : '',
        backend: typeof told.backend === 'string' ? told.backend : '',
        args: Array.isArray(told.args) ? told.args.filter((arg): arg is string => typeof arg === 'string') : []
      }
      launches.push(launch)
      // Kept out of `launches`, as the app keeps it out of the argument vector.
      apiKey =
        argValue(launch.args, '--api-key-file') !== null && typeof told.apiKey === 'string' && told.apiKey.length > 0
          ? told.apiKey
          : null
      if (state.fail.launch === 'mmproj' && launch.args.includes('--mmproj')) {
        send(res, 500, { code: 1 })
        return
      }
      state.serving = true
      send(res, 200, { ok: true })
      return
    }
    if (path === FAKE_LLAMA_STOP_PATH && method === 'POST') {
      stops += 1
      state.serving = false
      send(res, 200, { ok: true })
      return
    }

    // llama-server: nothing listens until a launch, and after a stop.
    if (llamaPaths.has(path)) {
      if (!state.serving) {
        drop(req)
        return
      }
      if (!hasKey(req)) {
        refused.push(`${method} ${path}`)
        send(res, 401, FAKE_LLAMA_KEY_ERROR)
        return
      }
      if ((path === '/v1/models' || path === '/models') && method === 'GET') {
        if (!failed('models', req, res)) send(res, 200, modelsBody())
        return
      }
      if (path === '/props' && method === 'GET') {
        if (!failed('props', req, res)) send(res, 200, propsBody())
        return
      }
      if (method === 'POST' && (path === '/v1/chat/completions' || path === '/chat/completions')) {
        if (state.fail.chat === 'error' || state.fail.chat === 'drop' || state.fail.chat === 'not-found') {
          failed('chat', req, res)
          return
        }
        await answerChat(res, raw)
        return
      }
      send(res, 404, { error: { code: 404, message: 'File Not Found', type: 'not_found_error' } })
      return
    }

    // GitHub's API: llama.cpp's releases.
    if (method === 'GET' && path === '/repos/ggml-org/llama.cpp/releases') {
      if (!failed('releases', req, res)) send(res, 200, state.releases.map((tag) => releaseJson(tag, origin)))
      return
    }
    const tagRead = /^\/repos\/ggml-org\/llama\.cpp\/releases\/tags\/([^/]+)$/u.exec(path)
    if (method === 'GET' && tagRead !== null) {
      if (failed('releases', req, res)) return
      const tag = decodeURIComponent(tagRead[1] ?? '')
      const known = state.releases.includes(tag) || tag === releaseRecording().installed.tag
      if (known) send(res, 200, releaseJson(tag, origin))
      else send(res, 404, { message: 'Not Found' })
      return
    }

    // github.com's release downloads.
    const download = new RegExp(`^${FAKE_LLAMA_RELEASES_PATH.replace(/\./gu, '\\.')}/([^/]+)/([^/]+)$`, 'u').exec(path)
    if (method === 'GET' && download !== null) {
      if (failed('archive', req, res)) return
      const tag = decodeURIComponent(download[1] ?? '')
      const name = decodeURIComponent(download[2] ?? '')
      const known = state.releases.includes(tag) || tag === releaseRecording().installed.tag
      if (!known || !releaseAssetNames(tag).includes(name)) {
        send(res, 404, 'Not Found', 'text/plain')
        return
      }
      await serveBytes(req, res, releaseAsset(tag, name).body, 'application/zip', state.fail.archive === 'short')
      return
    }

    // Hugging Face's API: the search, and a repository with its files.
    if (method === 'GET' && path === '/api/models') {
      if (!hubFailed(req, res)) answerHubSearch(res, url)
      return
    }
    const repositoryRead = /^\/api\/models\/([^/]+\/[^/]+)$/u.exec(path)
    if (method === 'GET' && repositoryRead !== null) {
      if (hubFailed(req, res)) return
      const id = decodeURIComponent(repositoryRead[1] ?? '')
      const renamed = state.repositories.find((one) => one.formerly?.includes(id))
      if (renamed !== undefined) {
        res.writeHead(307, { location: `/api/models/${renamed.id}${url.search}`, 'content-length': '0' })
        res.end()
        return
      }
      const known = state.repositories.find((one) => one.id === id)
      // A repository that does not exist answers as a private one does.
      if (known === undefined) send(res, 401, { error: 'Invalid username or password.' })
      else send(res, 200, hubDetail(known))
      return
    }

    // Hugging Face: `/<owner>/<name>/resolve/<revision>/<path>`.
    const resolved = /^\/([^/]+)\/([^/]+)\/resolve\/([^/]+)\/(.+)$/u.exec(path)
    if (method === 'GET' && resolved !== null) {
      if (failed('file', req, res)) return
      const repository = `${decodeURIComponent(resolved[1] ?? '')}/${decodeURIComponent(resolved[2] ?? '')}`
      const revision = decodeURIComponent(resolved[3] ?? '')
      const filePath = (resolved[4] ?? '').split('/').map(decodeURIComponent).join('/')
      const file = state.files.get(fileKey(repository, revision, filePath))
      if (file === undefined) {
        send(res, 404, 'Entry not found', 'text/plain')
        return
      }
      await serveBytes(req, res, file.body, 'application/octet-stream', state.fail.file === 'short')
      return
    }

    send(res, 404, 'Not Found', 'text/plain')
  }

  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = []
    req.on('data', (chunk: Buffer) => chunks.push(chunk))
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8')
      const headers: Record<string, string> = {}
      for (const [key, value] of Object.entries(req.headers)) {
        if (typeof value === 'string') headers[key] = value
        else if (Array.isArray(value)) headers[key] = value.join(', ')
      }
      requests.push({ method: req.method ?? 'GET', path: req.url ?? '/', headers, body: raw })
      route(req, res, raw).catch(() => {
        if (!res.headersSent) send(res, 500, { message: 'fake failure' })
        else res.destroy()
      })
    })
  })
  server.on('connection', (socket: Socket) => {
    sockets.add(socket)
    socket.on('close', () => sockets.delete(socket))
  })
  const port = await listenOnFetchablePort(server, '127.0.0.1')

  return {
    url: `http://127.0.0.1:${port}`,
    requests,
    launches,
    refused,
    get apiKey() {
      return apiKey
    },
    get stops() {
      return stops
    },
    get serving() {
      return state.serving
    },
    lastChat: () => lastChat,
    lastRequest: () => requests.at(-1) ?? null,
    set(next) {
      if (next.model !== undefined) state.model = next.model
      if (next.serving !== undefined) state.serving = next.serving
      if (next.nCtx !== undefined) state.nCtx = next.nCtx
      if (next.modalities !== undefined) state.modalities = next.modalities
      if (next.answer !== undefined) state.answer = next.answer
      if (next.toolCalls !== undefined) state.toolCalls = next.toolCalls
      if (next.windowCheck !== undefined) state.windowCheck = next.windowCheck
      if (next.releases !== undefined) state.releases = next.releases
      if (next.files !== undefined) state.files = servedFiles(next.files)
      if (next.repositories !== undefined) state.repositories = next.repositories
      if (next.fail !== undefined) state.fail = { ...next.fail }
      if (next.chunkDelayMs !== undefined) state.chunkDelayMs = next.chunkDelayMs
    },
    asset(tag, name) {
      return releaseAssetNames(tag).includes(name) ? releaseAsset(tag, name) : null
    },
    file(repository, revision, path) {
      return state.files.get(fileKey(repository, revision, path)) ?? null
    },
    close: () =>
      new Promise<void>((resolve) => {
        for (const socket of sockets) socket.destroy()
        server.close(() => resolve())
      })
  }
}

/** A text in a few deltas, as a stream delivers it: split after spaces, at most eight pieces. */
function pieces(text: string): string[] {
  if (text.length === 0) return []
  const words = text.split(/(?<= )/u)
  const size = Math.max(1, Math.ceil(words.length / 8))
  const out: string[] = []
  for (let index = 0; index < words.length; index += size) out.push(words.slice(index, index + size).join(''))
  return out
}

/** The file name a launch's `-m` names, for a test's assertion that never prints a whole path. */
export function launchedModelFile(launch: FakeLlamaLaunch): string | null {
  const path = argValue(launch.args, '-m')
  return path === null ? null : basename(path)
}
