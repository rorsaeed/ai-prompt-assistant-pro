import { spawn, type ChildProcess } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ProcessEntry } from '../../src/main/process/terminal'
import type { LocalEnhancerRuntimeOptions } from '../../src/main/local-enhancer'
import type { LocalEnhancerIsolation } from '../../src/main/local-enhancer-isolation'
import { startFakeLlama, type FakeLlama } from '../fixtures/local-enhancer/fake-llama'
import { writeOwnModel, writeOwnProjector } from '../fixtures/local-enhancer/own-gguf'

/**
 * the key of Built-in AI · Text's llama-server. A random one per launch, in a file of the launch's own temp
 * folder and nowhere else; sent on every request MAIN makes to that server and on no other; and a server a crashed run
 * left behind ended on the next launch, by its launch note alone. The two fakes refuse a request without the key, as
 * llama-server does, so every other suite that talks to them proves its own path sends it too.
 */

vi.mock('electron', () => ({
  app: { getAppPath: () => process.cwd(), on: () => undefined },
  ipcMain: { handle: () => undefined },
  BrowserWindow: { fromWebContents: () => null, getAllWindows: () => [] },
  shell: {}
}))

const { defaultConfig } = await import('@shared/config')
const { DEFAULT_LLAMA_CPP_BUILD } = await import('@shared/local-enhancer')
const { getLocalEnhancerAssets } = await import('./local-enhancer-test-catalog')
const { LLAMA_BUILD_MARKER, LOCAL_ENHANCER_LAUNCH_SENTENCES, LocalEnhancerRuntime } = await import(
  '../../src/main/local-enhancer'
)
const { LLAMA_KEY_FILE, LLAMA_LAUNCH_PREFIX, endLlamaLeftovers, isLlamaServerProgram, newLlamaServerKey } = await import(
  '../../src/main/local-enhancer-server'
)
const { SERVER_LAUNCH_NOTE } = await import('../../src/main/process/server-leftovers')
const { LocalEnhancerOwnFiles } = await import('../../src/main/local-enhancer-own-files')
const { localEnhancerOptionsFor } = await import('../../src/main/ipc/providers')
const { ApiClient } = await import('../../src/main/providers/api-client')

type Runtime = InstanceType<typeof LocalEnhancerRuntime>

vi.setConfig({ testTimeout: 60_000, hookTimeout: 60_000 })

const FAKE_SERVER = fileURLToPath(new URL('../fixtures/fake-llama-server.mjs', import.meta.url))
const MAIN = fileURLToPath(new URL('../../src/main', import.meta.url))
const MODEL = 'qwen35_4b_abliterated'
/** Every path of llama-server's the app asks. */
const LLAMA_PATHS = new Set(['/v1/models', '/props', '/v1/chat/completions'])

interface Launch {
  readonly file: string
  readonly args: readonly string[]
  readonly cwd: string
  /** The key file's content as the process was started. */
  readonly key: string
  readonly child: ChildProcess
}

let root: string
let temp: string
let work: string
let storage: string
let launches: Launch[]
let statuses: unknown[]
const runtimes: Runtime[] = []

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'apa-le-key-'))
  temp = join(root, 'temp')
  work = join(root, 'work')
  storage = join(root, 'store')
  mkdirSync(work, { recursive: true })
  launches = []
  statuses = []
})

afterEach(async () => {
  vi.restoreAllMocks()
  for (const runtime of runtimes.splice(0)) await runtime.dispose()
  for (const { child } of launches) child.kill('SIGKILL')
  rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

function seedInstall(at: string): void {
  const llama = join(at, 'runtime', 'llama_cpp')
  mkdirSync(llama, { recursive: true })
  writeFileSync(join(llama, 'llama-server.exe'), 'MZ')
  writeFileSync(join(llama, LLAMA_BUILD_MARKER), `${DEFAULT_LLAMA_CPP_BUILD}\n`)
  for (const spec of getLocalEnhancerAssets(MODEL)) {
    const folder = join(at, 'models', spec.targetFolder)
    mkdirSync(folder, { recursive: true })
    for (const file of spec.files) writeFileSync(join(folder, file), `local ${file}`)
  }
}

/** A runtime that starts the unit fake as a real process, as it starts llama-server. */
function realRuntime(
  options: Partial<LocalEnhancerRuntimeOptions> = {},
  env: (launch: number) => Record<string, string> = () => ({})
): Runtime {
  seedInstall(storage)
  const runtime = new LocalEnhancerRuntime({
    isolation: { mode: 'real' },
    env: {},
    defaultStorageRoot: storage,
    workDir: work,
    tempRoot: temp,
    readyTimeoutMs: 30_000,
    readyPollIntervalMs: 25,
    detectBackendImpl: () => 'cuda',
    onStatus: (status) => statuses.push(status),
    listProcessesImpl: () => Promise.reject(new Error('a test listed this computer’s processes')),
    killProcessByIdImpl: () => Promise.reject(new Error('a test ended a process of this computer')),
    spawnImpl: (file, args, cwd) => {
      const key = readFileSync(join(cwd, LLAMA_KEY_FILE), 'utf8').trim()
      const child = spawn(process.execPath, [FAKE_SERVER, ...args], {
        cwd,
        shell: false,
        env: { ...process.env, ...env(launches.length) }
      })
      launches.push({ file, args, cwd, key, child })
      return child
    },
    ...options
  })
  runtimes.push(runtime)
  return runtime
}

/** The launch folders there are now. */
function folders(): string[] {
  return existsSync(temp) ? readdirSync(temp) : []
}

async function until(predicate: () => boolean): Promise<void> {
  const deadline = Date.now() + 15_000
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error('Timed out waiting for a condition.')
    await new Promise((resolve) => setTimeout(resolve, 20))
  }
}

describe('the key of a launch', () => {
  it('is 256 random bits, never the same twice, and ends in the characters llama-server may log', () => {
    const keys = Array.from({ length: 20 }, newLlamaServerKey)
    expect(new Set(keys).size).toBe(20)
    for (const key of keys) expect(key).toMatch(/^[A-Za-z0-9_-]{43}-apa$/u)
  })

  it('goes to llama-server in a file of its launch’s own folder, by name, and to no other place', async () => {
    const logged: string[] = []
    vi.spyOn(console, 'log').mockImplementation((...parts: unknown[]) => void logged.push(parts.join(' ')))
    const runtime = realRuntime()
    await runtime.loadModel(MODEL)

    const launch = launches[0]!
    expect(launch.args[launch.args.indexOf('--api-key-file') + 1]).toBe('key.txt')
    expect(launch.args).not.toContain('--api-key')
    expect(dirname(launch.cwd)).toBe(temp)
    expect(basename(launch.cwd).startsWith(LLAMA_LAUNCH_PREFIX)).toBe(true)
    expect(runtime.server).toEqual({ baseUrl: runtime.serverBaseUrl, apiKey: launch.key })

    // The note a later launch finds a leftover by names the two processes, and nothing of the key.
    const note = JSON.parse(readFileSync(join(launch.cwd, SERVER_LAUNCH_NOTE), 'utf8')) as Record<string, unknown>
    expect(note).toEqual({ app: process.pid, appExe: process.execPath, server: launch.child.pid, exe: launch.file })

    // Not in the arguments, the status (which crosses the bridge), the console or the server's log.
    expect(launch.args.join(' ')).not.toContain(launch.key)
    expect(JSON.stringify([runtime.status(), ...statuses])).not.toContain(launch.key)
    expect(statuses.length).toBeGreaterThan(0)
    await runtime.unloadModel()
    const logs = readdirSync(work).filter((name) => name.endsWith('.log'))
    expect(logs).toHaveLength(1)
    await until(() => readFileSync(join(work, logs[0]!), 'utf8').includes('argv='))
    expect(readFileSync(join(work, logs[0]!), 'utf8')).not.toContain(launch.key)
    expect(logged.join('\n')).toContain('Starting llama-server')
    expect(logged.join('\n')).not.toContain(launch.key)
  })

  it('is asked of every web page and program: the server refuses a request without it', async () => {
    const runtime = realRuntime()
    await runtime.loadModel(MODEL)
    const base = runtime.serverBaseUrl ?? ''
    const body = JSON.stringify({ messages: [{ role: 'user', content: 'hi' }], stream: false })
    expect((await fetch(`${base}/v1/models`)).status).toBe(401)
    expect((await fetch(`${base}/v1/chat/completions`, { method: 'POST', body })).status).toBe(401)
    const withKey = { Authorization: `Bearer ${launches[0]!.key}` }
    expect((await fetch(`${base}/v1/chat/completions`, { method: 'POST', body, headers: withKey })).status).toBe(200)
  })

  it('is a new one at the next launch, and the old folder is gone with its server', async () => {
    const runtime = realRuntime()
    await runtime.loadModel(MODEL)
    expect(folders()).toHaveLength(1)
    await runtime.unloadModel()
    expect(runtime.server).toBeNull()
    expect(folders()).toEqual([])

    const again = await runtime.ensureServerReady(MODEL)
    expect(launches).toHaveLength(2)
    expect(launches[1]!.key).not.toBe(launches[0]!.key)
    expect(again?.apiKey).toBe(launches[1]!.key)
    // Gone too once the app's quit has waited for it.
    await runtime.dispose()
    expect(folders()).toEqual([])
  })

  it('is removed when the server crashes, when a start fails, and when the process cannot be started', async () => {
    const crashing = realRuntime()
    await crashing.loadModel(MODEL)
    await fetch(`${crashing.serverBaseUrl ?? ''}/__exit`)
    await until(() => crashing.status().state === 'error' && folders().length === 0)
    expect(crashing.server).toBeNull()

    const failing = realRuntime({}, () => ({ FAKE_LLAMA_EXIT_AFTER_MS: '30' }))
    await expect(failing.loadModel(MODEL)).rejects.toThrow('exited unexpectedly while starting')
    expect(folders()).toEqual([])

    const unstartable = realRuntime({
      spawnImpl: () => {
        throw new Error('spawn EACCES')
      }
    })
    await expect(unstartable.loadModel(MODEL)).rejects.toThrow('spawn EACCES')
    expect(folders()).toEqual([])
  })

  it('a program that refuses it is not our server: the load ends at once, not after the wait', async () => {
    let asked = 0
    const runtime = realRuntime({
      fetchImpl: () => {
        asked += 1
        return Promise.resolve(new Response('{}', { status: 401 }))
      }
    })
    await expect(runtime.loadModel(MODEL)).rejects.toThrow(LOCAL_ENHANCER_LAUNCH_SENTENCES.keyRefused('Qwen3.5-4B Vision GGUF'))
    expect(asked).toBe(1)
    expect(folders()).toEqual([])
  })
})

describe('every request MAIN makes to the server', () => {
  let fake: FakeLlama
  let dataRoot: string
  let runtime: Runtime
  let own: InstanceType<typeof LocalEnhancerOwnFiles>

  beforeEach(async () => {
    fake = await startFakeLlama({ model: 'own-gemma3-vision' })
    dataRoot = join(root, 'data-root')
    const folder = join(dataRoot, 'my-models')
    mkdirSync(folder, { recursive: true })
    await writeOwnModel(join(folder, 'lantern.gguf'))
    await writeOwnProjector(join(folder, 'lantern.BF16-mmproj.gguf'))
    const isolation: LocalEnhancerIsolation = { mode: 'fake', origin: fake.url, dataRoot }
    runtime = new LocalEnhancerRuntime({
      isolation,
      env: {},
      workDir: work,
      tempRoot: temp,
      readyPollIntervalMs: 25,
      detectBackendImpl: () => 'cuda',
      onStatus: (status) => statuses.push(status)
    })
    runtimes.push(runtime)
    seedInstall(runtime.storageRoot)
    own = new LocalEnhancerOwnFiles({
      policy: isolation,
      storageRoot: () => runtime.storageRoot,
      dataRoot: () => join(dataRoot, 'app'),
      dataFolders: () => [],
      settings: () => ({ folders: [folder], lmStudio: false }),
      home: join(root, 'home')
    })
    runtime.setOwnFiles(own)
  })

  afterEach(async () => {
    await fake.close()
  })

  function providerConfig(): ReturnType<typeof defaultConfig>['providers'][string] {
    return { ...defaultConfig().providers['local_enhancer']!, selected_models: [MODEL] }
  }

  async function chat(options: Partial<ReturnType<typeof localEnhancerOptionsFor>> = {}): Promise<string> {
    const ctx = {
      config: { get: () => defaultConfig(), providerConfig: () => providerConfig() },
      localEnhancer: runtime,
      ffmpeg: {},
      whisper: {}
    } as unknown as Parameters<typeof localEnhancerOptionsFor>[0]
    const { ensureServer, ...rest } = localEnhancerOptionsFor(ctx, [])
    const client = new ApiClient({
      provider: 'local_enhancer',
      baseUrl: '',
      providerConfig: providerConfig(),
      localEnhancer: { ...rest, ...(ensureServer === undefined ? {} : { ensureServer }), ...options }
    })
    let answer = ''
    for await (const chunk of client.streamChat({
      model: MODEL,
      messages: [{ id: 'u1', role: 'user', content: 'a lighthouse', displayContent: 'a lighthouse' } as never]
    })) {
      answer += chunk
    }
    return answer
  }

  it('and no other request does: the hosts the runtime reads are never told it', async () => {
    await runtime.loadModel(MODEL)
    await runtime.fetchLatestLlamaBuild()
    const others = fake.requests.filter((request) => !LLAMA_PATHS.has(request.path))
    expect(others.some((request) => request.path.startsWith('/repos/'))).toBe(true)
    for (const request of others) expect(request.headers['authorization']).toBeUndefined()
  })

  it('a stale key is refused, and the refusal is an error the user sees, never an answer', async () => {
    await runtime.loadModel(MODEL)
    const stale = { baseUrl: fake.url, apiKey: 'the-launch-before' }
    await expect(chat({ ensureServer: () => Promise.resolve(stale) })).rejects.toThrow('Local inference error 401')
    expect(fake.lastChat()).toBeNull()
  })

  it('no part of MAIN asks for the address without the key', () => {
    // `serverBaseUrl` is the status's, for the renderer; a request path takes `server`, which carries both.
    const users: string[] = []
    const walk = (folder: string): void => {
      for (const entry of readdirSync(folder, { withFileTypes: true })) {
        const path = join(folder, entry.name)
        if (entry.isDirectory()) walk(path)
        else if (entry.name.endsWith('.ts') && readFileSync(path, 'utf8').includes('serverBaseUrl')) users.push(entry.name)
      }
    }
    walk(MAIN)
    expect(users).toEqual(['local-enhancer.ts'])
  })
})

describe('the llama-server of a crashed run', () => {
  const appExe = 'C:\\Program Files\\AI Prompt Writer\\ai-prompt-writer.exe'
  const serverExe = 'C:\\Users\\u\\AppData\\Local\\ai_prompt_writer\\local_enhancer\\runtime\\llama_cpp\\llama-server.exe'

  function leftover(name: string, note: Record<string, unknown> | null): string {
    const folder = join(temp, `${LLAMA_LAUNCH_PREFIX}${name}`)
    mkdirSync(folder, { recursive: true })
    writeFileSync(join(folder, LLAMA_KEY_FILE), 'old-key\n')
    if (note !== null) writeFileSync(join(folder, SERVER_LAUNCH_NOTE), JSON.stringify(note))
    return folder
  }

  it('is one of the app’s own installs, wherever its archive put the program', () => {
    expect(isLlamaServerProgram(serverExe)).toBe(true)
    expect(isLlamaServerProgram(serverExe.replace('\\llama_cpp\\', '\\llama_cpp\\build\\bin\\'))).toBe(true)
    expect(isLlamaServerProgram('C:\\tools\\llama.cpp\\llama-server.exe')).toBe(false)
    expect(isLlamaServerProgram('C:\\tools\\llama_cpp\\llama-server.exe')).toBe(false)
    expect(isLlamaServerProgram(serverExe.replace('llama-server.exe', 'llama-cli.exe'))).toBe(false)
    expect(isLlamaServerProgram(serverExe.replace('\\llama_cpp\\', '\\sdcpp\\'))).toBe(false)
  })

  it('is ended with its folder; any other process, and another copy of the app’s, is left alone', async () => {
    const dead = leftover('dead', { app: 100, appExe, server: 200, exe: serverExe })
    const alive = leftover('alive', { app: 101, appExe, server: 201, exe: serverExe })
    const reused = leftover('reused', { app: 102, appExe, server: 202, exe: serverExe })
    const developer = leftover('developer', { app: 103, appExe, server: 204, exe: 'C:\\dev\\llama-server.exe' })
    const fresh = leftover('fresh', null)
    const old = leftover('old', null)
    const twoDaysAgo = new Date(Date.now() - 48 * 60 * 60 * 1000)
    utimesSync(old, twoDaysAgo, twoDaysAgo)
    const mine = leftover('mine', { app: 4242, appExe, server: 203, exe: serverExe })
    const processes: ProcessEntry[] = [
      { pid: 200, parent: 1, created: 1, path: serverExe },
      { pid: 101, parent: 1, created: 1, path: appExe },
      { pid: 201, parent: 101, created: 2, path: serverExe },
      // Process 202 is now another program; 102's app is gone.
      { pid: 202, parent: 1, created: 3, path: 'C:\\Windows\\notepad.exe' },
      { pid: 203, parent: 4242, created: 4, path: serverExe },
      { pid: 204, parent: 1, created: 5, path: 'C:\\dev\\llama-server.exe' },
      // A llama-server the app has no note of.
      { pid: 300, parent: 1, created: 6, path: serverExe }
    ]
    const killed: number[] = []
    const result = await endLlamaLeftovers({
      tempRoot: temp,
      currentPid: 4242,
      listProcesses: () => Promise.resolve(processes),
      killProcessById: (pid) => {
        killed.push(pid)
        return Promise.resolve()
      }
    })
    expect(killed).toEqual([200])
    expect(result.ended).toEqual([200])
    for (const folder of [dead, reused, developer, old]) expect(existsSync(folder)).toBe(false)
    for (const folder of [alive, fresh, mine]) expect(existsSync(folder)).toBe(true)
  })

  /** A program running in `folder`; Windows holds the folder only once the program is up, which its output says. */
  async function programIn(folder: string): Promise<ChildProcess> {
    const child = spawn(process.execPath, ['-e', 'console.log("up"); setInterval(() => undefined, 1000)'], { cwd: folder })
    await new Promise((resolve) => child.stdout.once('data', resolve))
    return child
  }

  it('is waited for until it is gone: the kill returns before the process lets go of its folder', async () => {
    // As measured on a real llama-server: `taskkill` came back about a second before the process ended.
    const dead = leftover('dead', null)
    const server = await programIn(dead)
    const pid = server.pid ?? 0
    writeFileSync(join(dead, SERVER_LAUNCH_NOTE), JSON.stringify({ app: 100, appExe, server: pid, exe: serverExe }))
    try {
      const result = await endLlamaLeftovers({
        tempRoot: temp,
        currentPid: 4242,
        listProcesses: () => Promise.resolve([{ pid, parent: 1, created: 1, path: serverExe }]),
        killProcessById: () => {
          setTimeout(() => server.kill('SIGKILL'), 500)
          return Promise.resolve()
        }
      })
      expect(result).toEqual({ ended: [pid], removed: [dead] })
      expect(folders()).toEqual([])

      // One that will not go is not waited for without end, and its folder is not said to be removed.
      const stuck = leftover('stuck', null)
      const held = await programIn(stuck)
      try {
        const heldPid = held.pid ?? 0
        writeFileSync(join(stuck, SERVER_LAUNCH_NOTE), JSON.stringify({ app: 100, appExe, server: heldPid, exe: serverExe }))
        const kept = await endLlamaLeftovers({
          tempRoot: temp,
          currentPid: 4242,
          listProcesses: () => Promise.resolve([{ pid: heldPid, parent: 1, created: 1, path: serverExe }]),
          killProcessById: () => Promise.resolve(),
          endedWaitMs: 300
        })
        expect(kept).toEqual({ ended: [heldPid], removed: [] })
        expect(existsSync(stuck)).toBe(true)
      } finally {
        const gone = new Promise((resolve) => held.once('exit', resolve))
        held.kill('SIGKILL')
        await gone
      }
    } finally {
      server.kill('SIGKILL')
    }
  })

  it('is ended from the runtime at launch, before the first server starts', async () => {
    const dead = leftover('dead', { app: 100, appExe, server: 200, exe: serverExe })
    const order: string[] = []
    let release: () => void = () => undefined
    const listed = new Promise<void>((resolve) => {
      release = resolve
    })
    const runtime = realRuntime({
      listProcessesImpl: async () => {
        await listed
        return [{ pid: 200, parent: 1, created: 1, path: serverExe }]
      },
      killProcessByIdImpl: (pid) => {
        order.push(`ended ${pid}`)
        return Promise.resolve()
      },
      findFreePortImpl: () => {
        order.push('starting')
        return Promise.reject(new Error('far enough'))
      }
    })
    void runtime.endLeftovers()
    const load = runtime.loadModel(MODEL)
    load.catch(() => undefined)
    await new Promise((resolve) => setTimeout(resolve, 100))
    expect(order).toEqual([])
    release()
    await expect(load).rejects.toThrow('far enough')
    expect(order).toEqual(['ended 200', 'starting'])
    expect(existsSync(dead)).toBe(false)
  })

  it('a Cancel is not held up by a sweep that is slow', async () => {
    leftover('dead', { app: 100, appExe, server: 200, exe: serverExe })
    const runtime = realRuntime({ listProcessesImpl: () => new Promise(() => undefined) })
    void runtime.endLeftovers()
    const load = runtime.loadModel(MODEL)
    load.catch(() => undefined)
    await until(() => runtime.status().statusText.length > 0 && runtime.preparing)
    runtime.cancel()
    await expect(load).rejects.toThrow('cancelled')
    expect(launches).toEqual([])
  })

  it('is never looked for under a test hook', async () => {
    const dead = leftover('dead', { app: 100, appExe, server: 200, exe: serverExe })
    for (const isolation of [
      { mode: 'off', dataRoot: root },
      { mode: 'fake', origin: 'http://127.0.0.1:9', dataRoot: root }
    ] as const) {
      const listProcessesImpl = vi.fn(() => Promise.resolve([]))
      await new LocalEnhancerRuntime({ isolation, env: {}, tempRoot: temp, listProcessesImpl }).endLeftovers()
      expect(listProcessesImpl).not.toHaveBeenCalled()
    }
    expect(existsSync(dead)).toBe(true)
  })
})
