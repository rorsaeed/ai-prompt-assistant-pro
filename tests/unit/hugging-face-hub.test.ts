import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { classifyGguf } from '@shared/gguf-models'
import { planHubRepository } from '@shared/hugging-face-models'
import { parseGraphicsMemory } from '../../src/main/graphics-memory'
import { HUB_PAGE_SIZE, HUB_SENTENCES, HubError, HuggingFaceHub, hubPageUrl } from '../../src/main/hugging-face/hub'
import type { LocalEnhancerIsolation } from '../../src/main/local-enhancer-isolation'
import { LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL } from '../../src/main/local-enhancer-isolation'
import { fakeLlamaFile, startFakeLlama, type FakeHubRepository, type FakeLlama } from '../fixtures/local-enhancer/fake-llama'
import { writeOwnModel } from '../fixtures/local-enhancer/own-gguf'

/** Hugging Face as the app reads it, against the fake and against its recorded answers. No test reaches the real one. */

const REVISION = 'c'.repeat(40)
const live = (): AbortSignal => new AbortController().signal
const recordings = (
  JSON.parse(readFileSync(join(__dirname, '../fixtures/local-enhancer/hugging-face-search.json'), 'utf8')) as {
    recordings: { name: string; response: { status: number; headers?: Record<string, string>; body?: unknown } }[]
  }
).recordings

/** A hub in a real launch whose every request a test answers. */
function answered(answer: (url: URL, init: RequestInit) => Response): { hub: HuggingFaceHub; asked: { url: URL; init: RequestInit }[] } {
  const asked: { url: URL; init: RequestInit }[] = []
  const fetchImpl = vi.fn((input: string | URL | Request, init: RequestInit = {}) => {
    const url = new URL(input instanceof Request ? input.url : input)
    asked.push({ url, init })
    return Promise.resolve(answer(url, init))
  }) as unknown as typeof fetch
  return { hub: new HuggingFaceHub({ policy: { mode: 'real' }, fetchImpl }), asked }
}

function replay(name: string): Response {
  const found = recordings.find((one) => one.name === name)
  if (found === undefined) throw new Error(`no recording ${name}`)
  const headers = new Headers()
  for (const key of ['link', 'location', 'x-error-message', 'ratelimit']) {
    const value = found.response.headers?.[key]
    if (value !== undefined) headers.set(key, value)
  }
  return new Response(found.response.body === undefined ? null : JSON.stringify(found.response.body), { status: found.response.status, headers })
}

describe('against the recorded answers', () => {
  it('asks for open GGUF repositories, with no account, and reads a page', async () => {
    const { hub, asked } = answered(() => replay('search-downloads'))
    const page = await hub.search('qwen3', 'downloads', null, live())
    expect(page.results).toHaveLength(19)
    expect(page.leftOut).toBe(1)
    expect(page.results[1]).toEqual({
      repository: 'unsloth/Qwen3.8-27B-GGUF',
      downloads: 8276511,
      likes: expect.any(Number) as number,
      updatedAt: expect.stringMatching(/^20\d\d-/u) as string,
      licence: 'apache-2.0'
    })
    const { url, init } = asked[0]!
    expect(url.origin).toBe('https://huggingface.co')
    expect(url.pathname).toBe('/api/models')
    expect(Object.fromEntries([...url.searchParams].filter(([key]) => key !== 'expand[]'))).toEqual({
      search: 'qwen3',
      filter: 'gguf',
      gated: 'false',
      sort: 'downloads',
      direction: '-1',
      limit: String(HUB_PAGE_SIZE)
    })
    expect(init.redirect).toBe('manual')
    expect(Object.keys(init.headers as Record<string, string>).sort()).toEqual(['Accept', 'User-Agent'])
  })

  it('takes only the cursor of the next page, and sends it to its own address', async () => {
    const { hub, asked } = answered(() => replay('search-downloads'))
    const page = await hub.search('qwen3', 'downloads', null, live())
    expect(page.cursor).toMatch(/^[\w-]+=*$/u)
    await hub.search('qwen3', 'downloads', page.cursor, live())
    expect(asked[1]!.url.origin).toBe('https://huggingface.co')
    expect(asked[1]!.url.searchParams.get('cursor')).toBe(page.cursor)
  })

  it('reads on past a page with nothing of use, three pages at the most', async () => {
    const { hub, asked } = answered(() => {
      const page = recordings.find((one) => one.name === 'search-whisper')!.response.body as { pipeline_tag?: string }[]
      return new Response(JSON.stringify(page.filter((row) => row.pipeline_tag !== undefined)), {
        headers: { link: '<https://elsewhere.example/api/models?cursor=abc>; rel="next"' }
      })
    })
    const page = await hub.search('whisper', 'downloads', null, live())
    expect(page.results).toEqual([])
    expect(page.cursor).toBe('abc')
    expect(asked).toHaveLength(3)
    expect(new Set(asked.map((one) => one.url.origin))).toEqual(new Set(['https://huggingface.co']))
  })

  it('finds nothing, plainly', async () => {
    const { hub } = answered(() => replay('search-none'))
    await expect(hub.search('zz', 'updated', null, live())).resolves.toEqual({ results: [], leftOut: 0, cursor: null })
  })

  it('reads a repository: its commit, and every file with its size and sha256', async () => {
    const { hub } = answered(() => replay('repository-split'))
    const repository = await hub.repository('unsloth/Qwen3.8-27B-GGUF', live())
    expect(repository.revision).toBe('4af51b3542f775b0a8e4b310bfb3f17e01c306c9')
    expect(repository.files.filter((file) => file.path.endsWith('.gguf')).every((file) => /^[0-9a-f]{64}$/u.test(file.sha256 ?? ''))).toBe(true)
    expect(repository.files.find((file) => file.path === 'README.md')?.sha256).toBeNull()
    expect(planHubRepository(repository.files).choices).toHaveLength(26)
  })

  it('follows a rename once, by its name alone', async () => {
    const { hub, asked } = answered((url) => (url.pathname === '/api/models/old/gpt2' ? replay('repository-renamed') : replay('repository-small')))
    await hub.repository('old/gpt2', live())
    expect(asked.map((one) => `${one.url.origin}${one.url.pathname}`)).toEqual([
      'https://huggingface.co/api/models/old/gpt2',
      'https://huggingface.co/api/models/openai-community/gpt2'
    ])
  })

  it('says a missing repository and a gated one apart, never in the server’s words', async () => {
    const missing = answered(() => replay('repository-missing'))
    await expect(missing.hub.repository('a/b', live())).rejects.toThrow(HUB_SENTENCES.notFound)
    const gated = answered(() => new Response(JSON.stringify({ id: 'a/b', gated: 'manual', sha: REVISION, siblings: [] })))
    await expect(gated.hub.repository('a/b', live())).rejects.toThrow(HUB_SENTENCES.account)
  })
})

describe('what it refuses', () => {
  it.each([
    ['another origin', 'https://elsewhere.example/api/models/a/b'],
    ['another path', '/login?next=/api/models/a/b'],
    ['a path above', '/api/models/a/b/../../../x'],
    ['no address', '']
  ])('a redirect to %s', async (_what, location) => {
    const { hub, asked } = answered(() => new Response(null, { status: 307, headers: { location } }))
    await expect(hub.repository('a/b', live())).rejects.toThrow(HUB_SENTENCES.unexpected)
    expect(asked).toHaveLength(1)
  })

  it('a second redirect', async () => {
    const { hub, asked } = answered(() => new Response(null, { status: 307, headers: { location: '/api/models/c/d' } }))
    await expect(hub.repository('a/b', live())).rejects.toBeInstanceOf(HubError)
    expect(asked).toHaveLength(2)
  })

  it('a redirect of a search', async () => {
    const { hub, asked } = answered(() => new Response(null, { status: 302, headers: { location: '/api/models/c/d' } }))
    await expect(hub.search('x', 'downloads', null, live())).rejects.toBeInstanceOf(HubError)
    expect(asked).toHaveLength(1)
  })

  it('an answer that is no list, no JSON, or no repository', async () => {
    await expect(answered(() => new Response('{"a":1}')).hub.search('x', 'downloads', null, live())).rejects.toThrow(HUB_SENTENCES.unexpected)
    await expect(answered(() => new Response('<html>')).hub.search('x', 'downloads', null, live())).rejects.toThrow(HUB_SENTENCES.unexpected)
    await expect(answered(() => new Response('{"id":"a/b"}')).hub.repository('a/b', live())).rejects.toThrow(HUB_SENTENCES.unexpected)
  })

  it('a repository name that is a path or an address, before any request', async () => {
    const { hub, asked } = answered(() => new Response('{}'))
    for (const name of ['../x', 'a/b/c', 'https://x/y', 'a', 'a/b?x=1']) await expect(hub.repository(name, live())).rejects.toBeInstanceOf(HubError)
    expect(asked).toEqual([])
    expect(() => hubPageUrl('a/b/c')).toThrow(HubError)
    expect(hubPageUrl('a/b')).toBe('https://huggingface.co/a/b')
  })

  it('a row that does not say it is open, one that is private, and one that is not a repository', async () => {
    const rows = [{ id: 'a/no-word' }, { id: 'a/private', gated: false, private: true }, { id: 'nonsense', gated: false }, { id: 'a/ok', gated: false }]
    const page = await answered(() => new Response(JSON.stringify(rows))).hub.search('x', 'downloads', null, live())
    expect(page.results.map((one) => one.repository)).toEqual(['a/ok'])
    expect(page.results[0]).toMatchObject({ downloads: 0, updatedAt: null, licence: null })
    expect(page.leftOut).toBe(3)
  })

  it('a sha256 whose size is not the file’s', async () => {
    const body = { id: 'a/b', gated: false, sha: REVISION, siblings: [{ rfilename: 'm.gguf', size: 5, lfs: { sha256: 'a'.repeat(64), size: 6 } }] }
    const repository = await answered(() => new Response(JSON.stringify(body))).hub.repository('a/b', live())
    expect(repository.files[0]?.sha256).toBeNull()
  })

  it('to ask anything under a test data root with no fake', async () => {
    const fetchImpl = vi.fn() as unknown as typeof fetch
    const hub = new HuggingFaceHub({ policy: { mode: 'off', dataRoot: tmpdir() }, fetchImpl })
    const file = { path: 'm.gguf', name: 'm.gguf', size: 10, sha256: 'a'.repeat(64) }
    await expect(hub.search('x', 'downloads', null, live())).rejects.toThrow(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
    await expect(hub.repository('a/b', live())).rejects.toThrow(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
    await expect(hub.header('a/b', REVISION, file, 'model', live())).rejects.toThrow(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
    expect(fetchImpl).not.toHaveBeenCalled()
  })
})

describe('against the fake', () => {
  let fake: FakeLlama
  let folder: string
  let policy: LocalEnhancerIsolation
  const repositories: FakeHubRepository[] = [
    { id: 'lamps/Lantern-GGUF', revision: REVISION, downloads: 10, tags: ['license:mit'], formerly: ['lamps/Old-GGUF'] },
    ...Array.from({ length: 50 }, (_, at) => ({ id: `lamps/Lamp-${at}-GGUF`, revision: REVISION, downloads: 100 + at }))
  ]
  beforeEach(async () => {
    folder = mkdtempSync(join(tmpdir(), 'apa-hub-'))
    fake = await startFakeLlama({ repositories })
    policy = { mode: 'fake', origin: fake.url, dataRoot: folder }
  })
  afterEach(async () => {
    await fake.close()
    rmSync(folder, { recursive: true, force: true })
  })

  it('pages, sorts and finds a renamed repository', async () => {
    const hub = new HuggingFaceHub({ policy })
    const first = await hub.search('lamp', 'downloads', null, live())
    expect(first.results).toHaveLength(HUB_PAGE_SIZE)
    expect(first.results[0]?.repository).toBe('lamps/Lamp-49-GGUF')
    const second = await hub.search('lamp', 'downloads', first.cursor, live())
    expect(second.results).toHaveLength(51 - HUB_PAGE_SIZE)
    expect(second.cursor).toBeNull()
    expect((await hub.repository('lamps/Old-GGUF', live())).repository).toBe('lamps/Lantern-GGUF')
  })

  it.each([
    ['error', HUB_SENTENCES.offline],
    ['drop', HUB_SENTENCES.offline],
    ['too-many', HUB_SENTENCES.tooMany(3)],
    ['large', HUB_SENTENCES.unexpected]
  ] as const)('says %s in the app’s words', async (failure, sentence) => {
    fake.set({ fail: { hub: failure } })
    const hub = new HuggingFaceHub({ policy })
    await expect(hub.search('lamp', 'downloads', null, live())).rejects.toThrow(sentence)
    await expect(hub.repository('lamps/Lantern-GGUF', live())).rejects.toThrow(sentence)
  })

  it('gives up after its time, and stops at once when it is cancelled', async () => {
    const never = ((_: string, init: RequestInit) =>
      new Promise((_resolve, reject) => init.signal?.addEventListener('abort', () => reject(init.signal?.reason as Error)))) as unknown as typeof fetch
    const hub = new HuggingFaceHub({ policy, fetchImpl: never, timeoutMs: 30 })
    await expect(hub.search('x', 'downloads', null, live())).rejects.toThrow(HUB_SENTENCES.offline)
    const controller = new AbortController()
    const reading = new HuggingFaceHub({ policy, fetchImpl: never }).search('x', 'downloads', null, controller.signal)
    controller.abort(new Error('stopped by the user'))
    await expect(reading).rejects.toThrow('stopped by the user')
  })

  it('reads a model’s header by ranges, without its weights', async () => {
    const path = join(folder, 'm.gguf')
    await writeOwnModel(path, { name: 'Lantern 4B', padBytes: 9 * 1024 * 1024 })
    const body = readFileSync(path)
    fake.set({ files: [{ repository: 'lamps/Lantern-GGUF', revision: REVISION, path: 'q/m.gguf', body }] })
    const hub = new HuggingFaceHub({ policy })
    const pin = { path: 'q/m.gguf', name: 'm.gguf', size: body.length, sha256: 'a'.repeat(64) }
    const header = await hub.header('lamps/Lantern-GGUF', REVISION, pin, 'model', live())
    if (!header.ok) throw new Error(header.refusal)
    expect(classifyGguf(header.header)).toMatchObject({ kind: 'model', name: 'Lantern 4B' })
    expect(header.bytesRead).toBeLessThanOrEqual(4 * 1024 * 1024)
    expect(fake.requests.every((one) => one.headers['range'] !== undefined)).toBe(true)
    // A file that is not there, one of another size, and a dropped connection are errors, never a refused file.
    await expect(hub.header('lamps/Lantern-GGUF', REVISION, { ...pin, path: 'gone.gguf' }, 'model', live())).rejects.toThrow(HUB_SENTENCES.fileGone)
    await expect(hub.header('lamps/Lantern-GGUF', REVISION, { ...pin, size: pin.size + 1 }, 'model', live())).rejects.toBeInstanceOf(HubError)
    fake.set({ fail: { file: 'drop' } })
    await expect(hub.header('lamps/Lantern-GGUF', REVISION, pin, 'model', live())).rejects.toThrow(HUB_SENTENCES.offline)
  })

  it('names a file that is no GGUF as one', async () => {
    const file = fakeLlamaFile('lamps/Lantern-GGUF', REVISION, 'm.gguf')
    fake.set({ files: [file] })
    const pin = { path: 'm.gguf', name: 'm.gguf', size: file.body.length, sha256: 'a'.repeat(64) }
    await expect(new HuggingFaceHub({ policy }).header('lamps/Lantern-GGUF', REVISION, pin, 'model', live())).resolves.toMatchObject({ ok: false, refusal: 'notGguf' })
  })

  it('never reads a whole file where a range was asked for', async () => {
    const { hub } = answered(() => new Response(new Uint8Array(100)))
    const pin = { path: 'm.gguf', name: 'm.gguf', size: 100, sha256: 'a'.repeat(64) }
    await expect(hub.header('a/b', REVISION, pin, 'model', live())).rejects.toBeInstanceOf(HubError)
  })
})

describe("the graphics card's memory", () => {
  const line = (hex: string): string => `HKEY_LOCAL_MACHINE\\SYSTEM\\X\\0000\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x${hex}\r\n\r\n`
  it('is the largest adapter’s, as reg.exe prints it', () => {
    expect(parseGraphicsMemory(line('600000000'))).toBe(24 * 1024 ** 3)
    expect(parseGraphicsMemory(line('8000000') + line('400000000'))).toBe(16 * 1024 ** 3)
  })
  it('is not known when nothing says it', () => {
    expect(parseGraphicsMemory('End of search: 0 match(es) found.')).toBeNull()
    expect(parseGraphicsMemory(line('0'))).toBeNull()
    expect(parseGraphicsMemory(line('ffffffffffffffff'))).toBeNull()
  })
})
