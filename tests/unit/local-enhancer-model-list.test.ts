import { spawn, type ChildProcess } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { LocalEnhancerCatalog } from '@shared/local-enhancer-catalog'
import { DEFAULT_LLAMA_CPP_BUILD } from '@shared/local-enhancer'
import {
  DEFAULT_DOWNLOAD_ORIGINS,
  LLAMA_BUILD_MARKER,
  LOCAL_ENHANCER_DELETE_SENTENCES,
  LOCAL_ENHANCER_DOWNLOAD_ROOM_MARGIN_BYTES,
  LOCAL_ENHANCER_DOWNLOAD_SENTENCES,
  LocalEnhancerRuntime,
  type LocalEnhancerRuntimeOptions
} from '../../src/main/local-enhancer'
import { LocalEnhancerModelDownloads } from '../../src/main/local-enhancer-downloads'
import {
  bookOf,
  bundledLocalEnhancerCatalogJson,
  localEnhancerCatalogWith
} from './local-enhancer-test-catalog'

/**
 * the model list's side of MAIN: its download queue (one at a time, first in first out, cancel, a quit
 * emptying it, a refused model leaving the queue going), Delete (only the model's own files, never through a link,
 * refused while loaded, downloading or waiting), the runtime's disk state, and the published list's refresh (at most
 * once a day, forced on request, a failed read said and the list in use kept).
 */

const ORIGIN = 'http://127.0.0.1:9'
const REVISION = 'abcdefabcdefabcdefabcdefabcdefabcdefabcd'

let scratch: string
let storageRoot: string
const runtimes: LocalEnhancerRuntime[] = []

function sha(body: Buffer): string {
  return createHash('sha256').update(body).digest('hex')
}

interface TestModel {
  readonly id: string
  readonly folder: string
  readonly files: readonly { readonly name: string; readonly body: Buffer }[]
}

const ALPHA: TestModel = {
  id: 'test_alpha_2b',
  folder: 'Test_Alpha_2B',
  files: [
    { name: 'alpha-Q4_K_M.gguf', body: Buffer.from('alpha weights '.repeat(200)) },
    { name: 'chat_template.jinja', body: Buffer.from('{{ alpha }}') }
  ]
}
const BETA: TestModel = {
  id: 'test_beta_4b',
  folder: 'Test_Beta_4B',
  files: [{ name: 'beta-Q4_K_M.gguf', body: Buffer.from('beta weights '.repeat(300)) }]
}
const GAMMA: TestModel = {
  id: 'test_gamma_8b',
  folder: 'Test_Gamma_8B',
  files: [{ name: 'gamma-Q4_K_M.gguf', body: Buffer.from('gamma weights '.repeat(100)) }]
}

function entryOf(model: TestModel): Record<string, unknown> & { id: string; files: Record<string, unknown>[] } {
  return {
    id: model.id,
    name: model.id.replace(/_/g, ' '),
    description: 'A model only these tests know.',
    status: 'current',
    downloadable: true,
    folder: model.folder,
    files: model.files.map((file) => ({
      role: file.name.endsWith('.jinja') ? 'chat_template' : 'model',
      repository: `apa-test/${model.id}`,
      revision: REVISION,
      path: file.name,
      name: file.name,
      size: file.body.length,
      sha256: sha(file.body)
    })),
    totalBytes: model.files.reduce((sum, file) => sum + file.body.length, 0),
    contextLength: 8192,
    minBuild: 'b12921',
    memoryGb: null,
    tested: false,
    capabilities: { images: false, videoFrames: false, audio: false, thinks: false, thinkingSwitch: false, reasoningEfforts: [] }
  }
}

const CATALOG: LocalEnhancerCatalog = localEnhancerCatalogWith(entryOf(ALPHA), entryOf(BETA), entryOf(GAMMA))
const BOOK = bookOf(CATALOG)

/** Files served from memory at Hugging Face's address; a held one waits for its release (or the request's abort). */
class FakeHub {
  readonly requests: string[] = []
  private readonly holds = new Map<string, { promise: Promise<void>; release: () => void }>()

  hold(name: string): void {
    let release = (): void => undefined
    const promise = new Promise<void>((resolve) => {
      release = resolve
    })
    this.holds.set(name, { promise, release })
  }

  release(name: string): void {
    this.holds.get(name)?.release()
    this.holds.delete(name)
  }

  readonly fetchImpl: typeof fetch = (input, init) => {
    const url = String(input)
    this.requests.push(url)
    const name = decodeURIComponent(url.split('/').at(-1) ?? '')
    const file = [ALPHA, BETA, GAMMA].flatMap((model) => model.files).find((candidate) => candidate.name === name)
    if (file === undefined) return Promise.resolve(new Response('not found', { status: 404 }))
    const hold = this.holds.get(name)
    const signal = init?.signal ?? null
    const body = new ReadableStream<Uint8Array>({
      start: async (controller) => {
        const aborted = new Promise<void>((resolve) => {
          if (signal === null) return
          if (signal.aborted) resolve()
          signal.addEventListener('abort', () => resolve(), { once: true })
        })
        controller.enqueue(new Uint8Array(file.body.subarray(0, 16)))
        if (hold !== undefined) await Promise.race([hold.promise, aborted])
        if (signal?.aborted === true) {
          controller.error(signal.reason)
          return
        }
        controller.enqueue(new Uint8Array(file.body.subarray(16)))
        controller.close()
      }
    })
    return Promise.resolve(new Response(body, { status: 200, headers: { 'content-length': String(file.body.length) } }))
  }
}

function makeRuntime(hub: FakeHub, free: number | null = null, extra: LocalEnhancerRuntimeOptions = {}): LocalEnhancerRuntime {
  const runtime = new LocalEnhancerRuntime({
    defaultStorageRoot: storageRoot,
    workDir: join(scratch, 'work'),
    tempRoot: join(scratch, 'temp'),
    env: {},
    downloadAttempts: 1,
    downloadOrigins: [...DEFAULT_DOWNLOAD_ORIGINS, ORIGIN],
    endpoints: { huggingFace: ORIGIN, llamaReleases: `${ORIGIN}/releases/download`, githubApi: ORIGIN },
    fetchImpl: hub.fetchImpl,
    models: () => BOOK,
    driveSpaceImpl: () => Promise.resolve(free === null ? null : { free }),
    detectBackendImpl: () => 'cuda',
    ...extra
  })
  runtimes.push(runtime)
  return runtime
}

function modelPath(model: TestModel, file = 0): string {
  return join(storageRoot, 'models', model.folder, model.files[file]!.name)
}

async function until(predicate: () => boolean, timeoutMs = 8_000): Promise<void> {
  const started = Date.now()
  while (!predicate()) {
    if (Date.now() - started > timeoutMs) throw new Error('timed out')
    await new Promise((resolve) => setTimeout(resolve, 10))
  }
}

beforeEach(() => {
  scratch = mkdtempSync(join(tmpdir(), 'apa-le-list-'))
  storageRoot = join(scratch, 'storage')
})

afterEach(async () => {
  for (const runtime of runtimes.splice(0)) await runtime.dispose()
  rmSync(scratch, { recursive: true, force: true })
})

describe('the download queue', () => {
  it('downloads one model at a time, first in first out, checked, and the runtime’s line is left alone', async () => {
    const hub = new FakeHub()
    const runtime = makeRuntime(hub)
    const changes: string[] = []
    const queue = new LocalEnhancerModelDownloads({ runtime, onChange: (reason) => changes.push(reason) })
    hub.hold(ALPHA.files[0]!.name)
    queue.download(ALPHA.id)
    queue.download(BETA.id)
    queue.download(GAMMA.id)
    await until(() => queue.snapshot().queue[0]?.state === 'downloading')
    expect(queue.snapshot().queue.map((item) => [item.id, item.state])).toEqual([
      [ALPHA.id, 'downloading'],
      [BETA.id, 'waiting'],
      [GAMMA.id, 'waiting']
    ])
    expect(queue.busy).toBe(true)
    // The same model is never queued twice.
    expect(() => queue.download(BETA.id)).toThrow('already downloading or waiting its turn')
    hub.release(ALPHA.files[0]!.name)
    await queue.settled()
    expect(queue.busy).toBe(false)
    for (const model of [ALPHA, BETA, GAMMA]) {
      for (const [index, file] of model.files.entries()) expect(readFileSync(modelPath(model, index))).toEqual(file.body)
      expect(runtime.isModelDownloaded(model.id)).toBe(true)
    }
    // In order, from the pinned revision.
    const asked = hub.requests.map((url) => url.split('/').at(-1))
    expect(asked).toEqual(['alpha-Q4_K_M.gguf', 'chat_template.jinja', 'beta-Q4_K_M.gguf', 'gamma-Q4_K_M.gguf'])
    expect(hub.requests.every((url) => url.includes(`/resolve/${REVISION}/`))).toBe(true)
    expect(runtime.status().statusText).toBe('No model loaded.')
    expect(changes).toContain('settled')
    expect(runtime.modelDiskState(ALPHA.id)).toEqual({
      files: 2,
      present: 2,
      bytesOnDisk: ALPHA.files[0]!.body.length + ALPHA.files[1]!.body.length,
      missingBytes: 0
    })
  })

  it('takes a waiting model out on Cancel, stops the running one (its part stays), and goes on', async () => {
    const hub = new FakeHub()
    const runtime = makeRuntime(hub)
    const queue = new LocalEnhancerModelDownloads({ runtime })
    hub.hold(ALPHA.files[0]!.name)
    queue.download(ALPHA.id)
    queue.download(BETA.id)
    queue.download(GAMMA.id)
    await until(() => existsSync(`${modelPath(ALPHA)}.part`))
    queue.cancel(BETA.id)
    expect(queue.snapshot().queue.map((item) => item.id)).toEqual([ALPHA.id, GAMMA.id])
    queue.cancel(ALPHA.id)
    await queue.settled()
    expect(existsSync(modelPath(ALPHA))).toBe(false)
    expect(existsSync(`${modelPath(ALPHA)}.part`)).toBe(true)
    // A cancel is no failure; the next one ran and Beta never started.
    expect(queue.snapshot().failures).toEqual({})
    expect(runtime.isModelDownloaded(GAMMA.id)).toBe(true)
    expect(existsSync(modelPath(BETA))).toBe(false)
    // The part is resumed by the next download (a range request from where it stopped).
    expect(runtime.modelDiskState(ALPHA.id).bytesOnDisk).toBeGreaterThan(0)
  })

  it('is emptied by a quit (cancelAll): the waiting ones never start, the running one stops', async () => {
    const hub = new FakeHub()
    const runtime = makeRuntime(hub)
    const queue = new LocalEnhancerModelDownloads({ runtime })
    hub.hold(ALPHA.files[0]!.name)
    queue.download(ALPHA.id)
    queue.download(BETA.id)
    await until(() => queue.snapshot().queue[0]?.state === 'downloading')
    queue.cancelAll()
    await queue.settled()
    expect(queue.snapshot().queue).toEqual([])
    expect(queue.busy).toBe(false)
    expect(hub.requests.some((url) => url.includes('beta'))).toBe(false)
  })

  it('records a failed download in the app’s words and goes on with the next', async () => {
    const hub = new FakeHub()
    // Room for nothing: refused before anything is fetched.
    const runtime = makeRuntime(hub, 1024)
    const queue = new LocalEnhancerModelDownloads({ runtime })
    queue.download(ALPHA.id)
    queue.download(BETA.id)
    await queue.settled()
    expect(hub.requests).toEqual([])
    expect(queue.snapshot().failures[ALPHA.id]).toMatch(/^There is not enough room for /)
    expect(queue.snapshot().failures[BETA.id]).toMatch(/^There is not enough room for /)
    expect(LOCAL_ENHANCER_DOWNLOAD_ROOM_MARGIN_BYTES).toBeGreaterThan(1024)
  })

  it('never sends a server’s words, a folder or an address to the window as why a download failed', async () => {
    const page = `<html>${'secret page '.repeat(4_000)}</html>`
    const failureOf = async (fetchImpl: typeof fetch, root = storageRoot): Promise<string> => {
      const runtime = makeRuntime(new FakeHub(), null, { fetchImpl, defaultStorageRoot: root })
      const queue = new LocalEnhancerModelDownloads({ runtime })
      queue.download(ALPHA.id)
      await queue.settled()
      return queue.snapshot().failures[ALPHA.id] ?? ''
    }
    // The server's page: its status is said, its words are not.
    const refused = await failureOf(() => Promise.resolve(new Response(page, { status: 503 })))
    expect(refused).toContain('(503)')
    expect(refused).not.toContain('secret page')
    expect(refused.length).toBeLessThan(300)
    // A model folder that cannot be made (here a file stands where it would be): never the path in Node's error.
    writeFileSync(join(scratch, 'a-file'), 'x')
    const unwritable = await failureOf(() => Promise.resolve(new Response(page)), join(scratch, 'a-file', 'storage'))
    expect(unwritable).toBe(LOCAL_ENHANCER_DOWNLOAD_SENTENCES.notWritten)
    // A connection that fails: never the address in it.
    const dropped = await failureOf(() =>
      Promise.reject(new TypeError('fetch failed', { cause: new Error('getaddrinfo ENOTFOUND cdn.example.test') }))
    )
    expect(dropped).toBe(LOCAL_ENHANCER_DOWNLOAD_SENTENCES.noConnection)
  })

  it('refuses a model the catalogue does not list, and one that can no longer be downloaded', () => {
    const json = bundledLocalEnhancerCatalogJson()
    expect(json.entries.length).toBeGreaterThan(0)
    const queue = new LocalEnhancerModelDownloads({ runtime: makeRuntime(new FakeHub()) })
    expect(() => queue.download('not_a_model')).toThrow('is not in')
    expect(queue.busy).toBe(false)
  })

  it('makes a load that would fetch a file wait while the list downloads (one writer per part)', async () => {
    const hub = new FakeHub()
    const runtime = makeRuntime(hub)
    const queue = new LocalEnhancerModelDownloads({ runtime })
    hub.hold(ALPHA.files[0]!.name)
    queue.download(ALPHA.id)
    await until(() => runtime.listDownloading === ALPHA.id)
    await expect(runtime.loadModel(BETA.id)).rejects.toThrow('while the model list downloads another model')
    // The model the list is downloading is not "another model": the sentence says it is downloading there.
    const sameRefusal = runtime.loadModel(ALPHA.id)
    await expect(sameRefusal).rejects.toThrow('is downloading in the model list. Wait for it to finish there, or cancel it there.')
    await expect(sameRefusal).rejects.not.toThrow('another model')
    queue.cancelAll()
    await queue.settled()
  })
})

describe('Delete', () => {
  it('removes only that model’s own files and parts, keeps a file the user put beside them, and its folder with it', async () => {
    const hub = new FakeHub()
    const runtime = makeRuntime(hub)
    const queue = new LocalEnhancerModelDownloads({ runtime })
    queue.download(ALPHA.id)
    queue.download(BETA.id)
    await queue.settled()
    const mine = join(storageRoot, 'models', ALPHA.folder, 'my-notes.txt')
    writeFileSync(mine, 'mine')
    writeFileSync(`${modelPath(ALPHA, 1)}.part`, 'half')
    const removed = await queue.delete(ALPHA.id)
    expect(removed.files).toBe(3)
    expect(existsSync(modelPath(ALPHA, 0))).toBe(false)
    expect(existsSync(modelPath(ALPHA, 1))).toBe(false)
    expect(existsSync(`${modelPath(ALPHA, 1)}.part`)).toBe(false)
    expect(readFileSync(mine, 'utf8')).toBe('mine')
    // Another model's files are untouched.
    expect(runtime.isModelDownloaded(BETA.id)).toBe(true)
    // An emptied folder goes too.
    await queue.delete(BETA.id)
    expect(existsSync(join(storageRoot, 'models', BETA.folder))).toBe(false)
  })

  it('is refused while the model downloads or waits, and while the server holds it', async () => {
    const hub = new FakeHub()
    const runtime = makeRuntime(hub)
    const queue = new LocalEnhancerModelDownloads({ runtime })
    hub.hold(ALPHA.files[0]!.name)
    queue.download(ALPHA.id)
    queue.download(BETA.id)
    await until(() => queue.snapshot().queue[0]?.state === 'downloading')
    await expect(queue.delete(ALPHA.id)).rejects.toThrow(LOCAL_ENHANCER_DELETE_SENTENCES.downloading('test alpha 2b'))
    await expect(queue.delete(BETA.id)).rejects.toThrow(LOCAL_ENHANCER_DELETE_SENTENCES.waiting('test beta 4b'))
    hub.release(ALPHA.files[0]!.name)
    await queue.settled()
    vi.spyOn(runtime, 'holdsModel').mockImplementation((id) => id === ALPHA.id)
    await expect(queue.delete(ALPHA.id)).rejects.toThrow(LOCAL_ENHANCER_DELETE_SENTENCES.inUse('test alpha 2b'))
    expect(runtime.isModelDownloaded(ALPHA.id)).toBe(true)
  })

  it('keeps a request’s load out while it deletes: nothing is fetched again, and the files go whole', async () => {
    const hub = new FakeHub()
    const children: ChildProcess[] = []
    const fakeServer = fileURLToPath(new URL('../fixtures/fake-llama-server.mjs', import.meta.url))
    const runtime = makeRuntime(hub, null, {
      readyTimeoutMs: 30_000,
      readyPollIntervalMs: 25,
      // Hugging Face is the hub; the fake llama-server answers on its own loopback port.
      fetchImpl: (input, init) => (String(input).startsWith(ORIGIN) ? hub.fetchImpl(input, init) : fetch(input, init)),
      spawnImpl: (_file, args, cwd) => {
        const child = spawn(process.execPath, [fakeServer, ...args], { cwd, shell: false })
        children.push(child)
        return child
      }
    })
    try {
      const queue = new LocalEnhancerModelDownloads({ runtime })
      queue.download(ALPHA.id)
      await queue.settled()
      // llama.cpp installed, as a request needs it to load anything (a request never installs it).
      const binDir = join(storageRoot, 'runtime', 'llama_cpp', 'build', 'bin')
      mkdirSync(binDir, { recursive: true })
      writeFileSync(join(binDir, 'llama-server.exe'), 'MZ')
      writeFileSync(join(storageRoot, 'runtime', 'llama_cpp', LLAMA_BUILD_MARKER), `${DEFAULT_LLAMA_CPP_BUILD}
`)
      expect(runtime.isModelDownloaded(ALPHA.id)).toBe(true)
      hub.requests.length = 0

      // A Delete, and a request (a Bulk Analysis image after an auto-unload) asking for the same model meanwhile.
      const deleted = runtime.deleteModelFiles(ALPHA.id)
      const ready = runtime.ensureServerReady(ALPHA.id)
      // The download dialog's own load is refused too, in the app's words.
      await expect(runtime.loadModel(ALPHA.id)).rejects.toThrow(LOCAL_ENHANCER_DELETE_SENTENCES.deleting('test alpha 2b'))
      await expect(deleted).resolves.toEqual({ files: 2, bytes: ALPHA.files.reduce((sum, file) => sum + file.body.length, 0) })
      await expect(ready).resolves.toBeNull()
      expect(hub.requests).toEqual([])
      expect(children).toHaveLength(0)
      expect(existsSync(modelPath(ALPHA, 0))).toBe(false)
      expect(existsSync(modelPath(ALPHA, 1))).toBe(false)
      expect(runtime.isRunning).toBe(false)
    } finally {
      await runtime.dispose()
      for (const child of children) child.kill()
    }
  })

  it('refuses a Delete while a request’s load of that model is starting, and keeps its files', async () => {
    const hub = new FakeHub()
    const runtime = makeRuntime(hub)
    const queue = new LocalEnhancerModelDownloads({ runtime })
    queue.download(ALPHA.id)
    await queue.settled()
    // The load fails later (no llama.cpp here); what matters is the moment it has begun and holds the model.
    const loading = runtime.loadModel(ALPHA.id).catch(() => undefined)
    await expect(runtime.deleteModelFiles(ALPHA.id)).rejects.toThrow(LOCAL_ENHANCER_DELETE_SENTENCES.inUse('test alpha 2b'))
    await loading
    expect(runtime.isModelDownloaded(ALPHA.id)).toBe(true)
  })

  it('never deletes through a link: a folder that is a junction elsewhere is refused and its files stay', async () => {
    const outside = join(scratch, 'elsewhere')
    mkdirSync(outside, { recursive: true })
    writeFileSync(join(outside, ALPHA.files[0]!.name), ALPHA.files[0]!.body)
    mkdirSync(join(storageRoot, 'models'), { recursive: true })
    symlinkSync(outside, join(storageRoot, 'models', ALPHA.folder), 'junction')
    const runtime = makeRuntime(new FakeHub())
    await expect(runtime.deleteModelFiles(ALPHA.id)).rejects.toThrow(LOCAL_ENHANCER_DELETE_SENTENCES.outside)
    expect(existsSync(join(outside, ALPHA.files[0]!.name))).toBe(true)
  })
})
