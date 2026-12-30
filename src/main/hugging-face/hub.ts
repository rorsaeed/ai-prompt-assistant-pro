import { z } from 'zod'
import type { GgufHeaderResult } from '@shared/gguf-models'
import {
  hubIsOtherPurpose,
  hubLicence,
  type HubFile,
  type HubPinnedFile,
  type HubSort
} from '@shared/hugging-face-models'
import { HUGGING_FACE_REPOSITORY, HUGGING_FACE_REVISION } from '@shared/local-enhancer-catalog'
import { GGUF_READ_LIMITS, readGgufHeaderFrom } from '../gguf-header'
import { DEFAULT_DOWNLOAD_ORIGINS, DEFAULT_ENDPOINTS, assertAllowedDownloadUrl, huggingFaceFileUrl } from '../local-enhancer'
import { localEnhancerFakeEndpoints, localEnhancerNetworkProblem, type LocalEnhancerIsolation } from '../local-enhancer-isolation'

/**
 * Hugging Face as Built-in AI · Text's search reads it: the only file that asks its API. Public reads with no
 * account, no key and no cookie, sent when the user searches, opens a result or downloads one, and never otherwise.
 *
 * - The isolation policy is asked before any request; a test's fake stands in at the real host's own paths.
 * - Every address is built here from a repository, a commit and a path, and is the API's or a file's: an answer never
 *   names where to go next. Of a `Link` header only the cursor is taken; of a redirect (a renamed repository) only the
 *   new `owner/name`, on the same origin, once.
 * - Every answer is bounded in time and size and held to a schema; what a server says never reaches the user, only the
 *   app's own sentences (`HUB_SENTENCES`).
 * - A repository's name is held to its own pattern; a file's name is plain text once it is planned (`planHubRepository`).
 */

const USER_AGENT = 'ai-prompt-writer/1'
const TIMEOUT_MS = 15_000
/** How many repositories one read asks for (the API answered 20 in 11 KB). */
export const HUB_PAGE_SIZE = 40
/** The most pages one search or *Show more* reads on when a page holds nothing the app can use. */
const MAX_PAGES_PER_READ = 3
const SEARCH_MAX_BYTES = 2 * 1024 * 1024
const REPOSITORY_MAX_BYTES = 8 * 1024 * 1024
/** A repository's answer took 1.2 s with its scan; the files' beginnings are larger and slower. */
const RANGE_TIMEOUT_MS = 60_000
const MODEL_HEADER_CHUNK_BYTES = 4 * 1024 * 1024
const PROJECTOR_HEADER_CHUNK_BYTES = 64 * 1024

export const HUB_SENTENCES = {
  offline: 'Hugging Face did not answer. Check the internet connection, then try again.',
  notFound: 'Hugging Face does not offer that repository any more, or only to some accounts.',
  account: 'That repository asks for a Hugging Face account and its terms, so the app cannot download from it.',
  unexpected: 'Hugging Face gave an answer the app does not understand. Try again later.',
  fileGone: 'Hugging Face does not offer that file any more. Open the repository again to see what it holds now.',
  tooMany: (minutes: number): string =>
    `Hugging Face has had too many requests from this connection. Try again in ${minutes <= 1 ? 'a minute' : `${minutes} minutes`}.`
} as const

/** A read of Hugging Face that failed, in the app's own words. */
export class HubError extends Error {}

/** One repository of a search's answer. */
export interface HubListing {
  readonly repository: string
  readonly downloads: number
  readonly likes: number
  /** ISO 8601, as Hugging Face gives it; null when it gives none. */
  readonly updatedAt: string | null
  readonly licence: string | null
}

export interface HubPage {
  readonly results: readonly HubListing[]
  /** Repositories read and left out: no language model by their own tag, or in need of an account. */
  readonly leftOut: number
  /** Where the next page starts; null at the end. */
  readonly cursor: string | null
}

/** A repository at one commit. */
export interface HubRepository extends HubListing {
  readonly revision: string
  readonly files: readonly HubFile[]
  /** Files Hugging Face's own scan marks unsafe: never offered. */
  readonly unsafe: ReadonlySet<string>
}

const count = z.number().int().nonnegative().catch(0)
const listingSchema = z.object({
  id: z.string().regex(HUGGING_FACE_REPOSITORY),
  downloads: count,
  likes: count,
  lastModified: z.string().datetime().nullable().catch(null),
  pipeline_tag: z.string().nullable().catch(null),
  tags: z.array(z.string()).max(2000).catch([]),
  // Never assumed: a repository that does not say it is open is not offered.
  gated: z.union([z.boolean(), z.string()]),
  private: z.boolean().catch(false),
  disabled: z.boolean().catch(false)
})

const repositorySchema = listingSchema.extend({
  sha: z.string().regex(HUGGING_FACE_REVISION),
  siblings: z
    .array(
      z.object({
        rfilename: z.string().min(1).max(1000),
        size: z.number().int().nonnegative().nullable().catch(null),
        lfs: z.object({ sha256: z.string().regex(/^[0-9a-fA-F]{64}$/u), size: z.number().int().nonnegative() }).nullable().catch(null)
      })
    )
    .max(20_000),
  securityRepoStatus: z
    .object({ filesWithIssues: z.array(z.object({ path: z.string(), level: z.string() })).catch([]) })
    .nullable()
    .catch(null)
})

const SORT_FIELDS: Readonly<Record<HubSort, string>> = { downloads: 'downloads', trending: 'trendingScore', updated: 'lastModified' }
const EXPANDED = ['downloads', 'likes', 'lastModified', 'pipeline_tag', 'tags', 'gated', 'private', 'disabled'] as const
const MAX_CURSOR_CHARS = 4000

function listingOf(row: z.infer<typeof listingSchema>): HubListing {
  return { repository: row.id, downloads: row.downloads, likes: row.likes, updatedAt: row.lastModified, licence: hubLicence(row.tags) }
}

export interface HuggingFaceHubOptions {
  readonly policy: LocalEnhancerIsolation
  readonly fetchImpl?: typeof fetch
  readonly timeoutMs?: number
}

export class HuggingFaceHub {
  private readonly base: string
  private readonly origins: readonly string[]
  private readonly fetchImpl: typeof fetch
  private readonly timeoutMs: number

  constructor(private readonly options: HuggingFaceHubOptions) {
    const fake = localEnhancerFakeEndpoints(options.policy)
    this.base = fake?.huggingFace ?? DEFAULT_ENDPOINTS.huggingFace
    this.origins = options.policy.mode === 'fake' ? [options.policy.origin] : DEFAULT_DOWNLOAD_ORIGINS
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch
    this.timeoutMs = options.timeoutMs ?? TIMEOUT_MS
  }

  /** One search, or its next page: open repositories of GGUF files, those that say they are something else left out. */
  async search(words: string, sort: HubSort, cursor: string | null, signal: AbortSignal): Promise<HubPage> {
    const results: HubListing[] = []
    let leftOut = 0
    let next = cursor
    for (let page = 0; page < MAX_PAGES_PER_READ; page += 1) {
      const query = new URLSearchParams({ search: words, filter: 'gguf', gated: 'false', sort: SORT_FIELDS[sort], direction: '-1', limit: String(HUB_PAGE_SIZE) })
      for (const field of EXPANDED) query.append('expand[]', field)
      if (next !== null) query.set('cursor', next)
      const { body, link } = await this.json(`/api/models?${query.toString()}`, SEARCH_MAX_BYTES, signal, null)
      if (!Array.isArray(body)) throw new HubError(HUB_SENTENCES.unexpected)
      for (const one of body as unknown[]) {
        const row = listingSchema.safeParse(one)
        if (!row.success || row.data.gated !== false || row.data.private || row.data.disabled || hubIsOtherPurpose(row.data.pipeline_tag)) leftOut += 1
        else results.push(listingOf(row.data))
      }
      next = cursorOf(link, this.base)
      if (results.length > 0 || next === null) break
    }
    return { results, leftOut, cursor: next }
  }

  /** A repository as it is now: its commit, and every file with its size and sha256, in one answer. */
  async repository(repository: string, signal: AbortSignal): Promise<HubRepository> {
    if (!HUGGING_FACE_REPOSITORY.test(repository)) throw new HubError(HUB_SENTENCES.notFound)
    const { body } = await this.json(repositoryPath(repository), REPOSITORY_MAX_BYTES, signal, repository)
    const parsed = repositorySchema.safeParse(body)
    if (!parsed.success) throw new HubError(HUB_SENTENCES.unexpected)
    const row = parsed.data
    if (row.gated !== false) throw new HubError(HUB_SENTENCES.account)
    if (row.private || row.disabled) throw new HubError(HUB_SENTENCES.notFound)
    return {
      ...listingOf(row),
      revision: row.sha,
      files: row.siblings.map((file) => ({
        path: file.rfilename,
        size: file.lfs?.size ?? file.size ?? 0,
        // Two sizes for one file: its declaration is not one the app can hold it to.
        sha256: file.lfs !== null && (file.size === null || file.size === file.lfs.size) ? file.lfs.sha256.toLowerCase() : null
      })),
      unsafe: new Set(
        (row.securityRepoStatus?.filesWithIssues ?? []).filter((one) => one.level === 'unsafe' || one.level === 'suspicious').map((one) => one.path)
      )
    }
  }

  /**
   * The header of a file at a pinned commit, read by ranges: a few MB of a model (its tokenizer is in there), a few KB
   * of a projector. These bytes come before the sha256 can be checked, so what they say only spares a useless download
   * and picks a projector; the file is read again from the disk once it is checked.
   */
  async header(
    repository: string,
    revision: string,
    file: HubPinnedFile,
    kind: 'model' | 'projector',
    signal: AbortSignal
  ): Promise<GgufHeaderResult> {
    this.assertNetwork()
    const url = huggingFaceFileUrl(this.base, { repository, revision, path: file.path })
    assertAllowedDownloadUrl(url, this.origins)
    return readGgufHeaderFrom(
      {
        size: file.size,
        read: async (buffer, offset, length, position) => {
          const bytes = await this.range(url, position, length, file.size, signal)
          bytes.copy(buffer, offset)
          return { bytesRead: bytes.length }
        }
      },
      { ...GGUF_READ_LIMITS, chunkBytes: kind === 'model' ? MODEL_HEADER_CHUNK_BYTES : PROJECTOR_HEADER_CHUNK_BYTES }
    )
  }

  private assertNetwork(): void {
    const problem = localEnhancerNetworkProblem(this.options.policy)
    if (problem !== null) throw new HubError(problem)
  }

  /** Exactly `length` bytes at `position`, or an error: a server that answers with the whole file is not read. */
  private async range(url: string, position: number, length: number, size: number, signal: AbortSignal): Promise<Buffer> {
    return this.bounded(signal, RANGE_TIMEOUT_MS, async (both) => {
      // A file's address redirects to Hugging Face's storage, whose hosts change: followed, as a download's is
      //.
      const response = await this.fetchImpl(url, {
        headers: { 'User-Agent': USER_AGENT, Range: `bytes=${position}-${position + length - 1}` },
        signal: both
      })
      const range = /^bytes (\d+)-(\d+)\/(\d+)$/u.exec(response.headers.get('content-range') ?? '')
      if (response.status !== 206 || range === null || Number(range[1]) !== position || Number(range[2]) !== position + length - 1 || Number(range[3]) !== size) {
        await response.body?.cancel().catch(() => undefined)
        throw new HubError(refusal(response, HUB_SENTENCES.fileGone))
      }
      const bytes = await readBoundedBytes(response, length)
      if (bytes === null || bytes.length !== length) throw new HubError(HUB_SENTENCES.offline)
      return bytes
    })
  }

  /** An API answer as JSON. `renamed` is the repository asked for, when a redirect to its new name may be followed. */
  private async json(
    path: string,
    maxBytes: number,
    signal: AbortSignal,
    renamed: string | null
  ): Promise<{ readonly body: unknown; readonly link: string | null }> {
    this.assertNetwork()
    const url = `${this.base}${path}`
    assertAllowedDownloadUrl(url, this.origins)
    return this.bounded(signal, this.timeoutMs, async (both) => {
      let response = await this.get(url, both)
      if (renamed !== null && response.status >= 300 && response.status < 400) {
        await response.body?.cancel().catch(() => undefined)
        const now = renamedTo(response.headers.get('location'), this.base)
        if (now === null) throw new HubError(HUB_SENTENCES.unexpected)
        response = await this.get(`${this.base}${repositoryPath(now)}`, both)
      }
      if (response.status !== 200) {
        await response.body?.cancel().catch(() => undefined)
        throw new HubError(refusal(response, HUB_SENTENCES.notFound))
      }
      const declared = Number.parseInt(response.headers.get('content-length') ?? '', 10)
      if (Number.isFinite(declared) && declared > maxBytes) {
        await response.body?.cancel().catch(() => undefined)
        throw new HubError(HUB_SENTENCES.unexpected)
      }
      const text = await readBounded(response, maxBytes)
      if (text === null) throw new HubError(HUB_SENTENCES.unexpected)
      try {
        return { body: JSON.parse(text) as unknown, link: response.headers.get('link') }
      } catch {
        throw new HubError(HUB_SENTENCES.unexpected)
      }
    })
  }

  private get(url: string, signal: AbortSignal): Promise<Response> {
    return this.fetchImpl(url, { headers: { Accept: 'application/json', 'User-Agent': USER_AGENT }, redirect: 'manual', signal })
  }

  /** Runs one read under the caller's signal and a time limit; a cancel is thrown as it is, any other failure is said. */
  private async bounded<T>(signal: AbortSignal, timeoutMs: number, read: (signal: AbortSignal) => Promise<T>): Promise<T> {
    signal.throwIfAborted()
    try {
      return await read(AbortSignal.any([signal, AbortSignal.timeout(timeoutMs)]))
    } catch (error) {
      signal.throwIfAborted()
      throw error instanceof HubError ? error : new HubError(HUB_SENTENCES.offline, { cause: error })
    }
  }
}

function repositoryPath(repository: string): string {
  return `/api/models/${repository}?blobs=true&securityStatus=true`
}

/** The page of a repository, for *Open on Hugging Face*: built here, from the name alone. */
export function hubPageUrl(repository: string): string {
  if (!HUGGING_FACE_REPOSITORY.test(repository)) throw new HubError(HUB_SENTENCES.notFound)
  return `${DEFAULT_ENDPOINTS.huggingFace}/${repository}`
}

/** The new `owner/name` a renamed repository's redirect gives, on the same origin; null for any other redirect. */
function renamedTo(location: string | null, base: string): string | null {
  if (location === null) return null
  try {
    const target = new URL(location, base)
    const name = target.origin === new URL(base).origin ? /^\/api\/models\/([^/]+\/[^/]+)$/u.exec(target.pathname)?.[1] : undefined
    return name !== undefined && HUGGING_FACE_REPOSITORY.test(name) ? name : null
  } catch {
    return null
  }
}

/** The cursor of the next page in a `Link` header; nothing else of its address is used. */
function cursorOf(link: string | null, base: string): string | null {
  const next = /<([^<>]+)>\s*;\s*rel="next"/u.exec(link ?? '')?.[1]
  if (next === undefined) return null
  try {
    const cursor = new URL(next, base).searchParams.get('cursor')
    return cursor !== null && cursor.length > 0 && cursor.length <= MAX_CURSOR_CHARS ? cursor : null
  } catch {
    return null
  }
}

/** The app's sentence for a refused read. A missing repository reads 401, as a private one does (measured). */
function refusal(response: Response, gone: string): string {
  if (response.status === 429) {
    const seconds = Number(/(?:^|;)\s*t=(\d+)/u.exec(response.headers.get('ratelimit') ?? '')?.[1] ?? response.headers.get('retry-after') ?? '300')
    return HUB_SENTENCES.tooMany(Number.isFinite(seconds) ? Math.min(60, Math.ceil(seconds / 60)) : 5)
  }
  if (response.status === 401 || response.status === 403) {
    return response.headers.get('x-error-code') === 'GatedRepo' ? HUB_SENTENCES.account : gone
  }
  if (response.status === 404) return gone
  return response.status >= 500 ? HUB_SENTENCES.offline : HUB_SENTENCES.unexpected
}

/** A body's bytes, read no further than `limit`: null once it passes it. */
export async function readBoundedBytes(response: Response, limit: number): Promise<Buffer | null> {
  if (response.body === null) return Buffer.alloc(0)
  const reader: ReadableStreamDefaultReader<Uint8Array> = response.body.getReader()
  const chunks: Uint8Array[] = []
  let total = 0
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) return Buffer.concat(chunks)
      total += value.length
      if (total > limit) return null
      chunks.push(value)
    }
  } finally {
    await reader.cancel().catch(() => undefined)
    reader.releaseLock()
  }
}

/** A body's text, read no further than `limit` bytes: null (and the rest left unread) once it passes it. */
async function readBounded(response: Response, limit: number): Promise<string | null> {
  if (response.body === null) return ''
  const reader: ReadableStreamDefaultReader<Uint8Array> = response.body.getReader()
  const chunks: Uint8Array[] = []
  let total = 0
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      total += value.length
      if (total > limit) return null
      chunks.push(value)
    }
  } finally {
    await reader.cancel().catch(() => undefined)
    reader.releaseLock()
  }
  return new TextDecoder().decode(Buffer.concat(chunks))
}
