import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

/**
 * the search of Hugging Face over the bridge: what its channels take (words, a repository's name, an id MAIN
 * gave), what they answer (names, sizes, states; never an address, a path, a commit or a hash), that nothing is asked
 * before the user searches or in a test launch, and that no file of the user's own can be cancelled or deleted by them.
 */

const ipc = vi.hoisted(() => ({ handlers: new Map<string, (event: unknown, raw?: unknown) => Promise<unknown>>(), browser: [] as string[] }))
vi.mock('electron', () => ({
  app: { getAppPath: () => process.cwd(), getPath: () => process.cwd(), on: () => undefined },
  ipcMain: {
    handle: (channel: string, fn: (event: unknown, raw?: unknown) => Promise<unknown>): void => {
      ipc.handlers.set(channel, fn)
    }
  },
  BrowserWindow: { getAllWindows: () => [], fromWebContents: () => null },
  nativeTheme: { shouldUseDarkColors: false },
  screen: {},
  shell: {
    openPath: vi.fn(async () => ''),
    openExternal: vi.fn(async (url: string) => {
      ipc.browser.push(url)
    })
  },
  dialog: {}
}))

const shared = await import('@shared/ipc')
const { IPC } = shared
const { LocalEnhancerRuntime } = await import('../../src/main/local-enhancer')
const { registerLocalEnhancer, localEnhancerDownloads, localEnhancerModelListView, localEnhancerOwnFiles } = await import('../../src/main/ipc/local-enhancer')
const { ConfigStore } = await import('../../src/main/config-store')
const { LOCAL_ENHANCER_OWN_FILE_SENTENCES } = await import('@shared/local-enhancer-own-files')
const { LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL } = await import('../../src/main/local-enhancer-isolation')
const { isMachineBoundProviderValue } = await import('@shared/settings-file')
const { startFakeLlama } = await import('../fixtures/local-enhancer/fake-llama')
const { writeOwnModel } = await import('../fixtures/local-enhancer/own-gguf')
type Fake = Awaited<ReturnType<typeof startFakeLlama>>
type IpcContext = import('../../src/main/ipc/context').IpcContext
type AppPaths = import('../../src/main/paths').AppPaths
type ModelList = import('@shared/ipc').LocalEnhancerModelList
type Repository = import('@shared/ipc').LocalEnhancerHubRepository
type DownloadResult = import('@shared/ipc').LocalEnhancerHubDownloadResult

const REPOSITORY = 'lamps/Lantern-GGUF'
const REVISION = 'd4'.repeat(20)
const OWN = 'own:0123456789abcdef'

let root: string
let fake: Fake
const runtimes: InstanceType<typeof LocalEnhancerRuntime>[] = []

function setup(mode: 'fake' | 'off' = 'fake'): IpcContext {
  const dataDir = join(root, 'data')
  mkdirSync(dataDir, { recursive: true })
  const runtime = new LocalEnhancerRuntime({
    isolation: mode === 'fake' ? { mode, origin: fake.url, dataRoot: root } : { mode, dataRoot: root },
    env: {},
    workDir: join(root, 'work'),
    tempRoot: join(root, 'temp'),
    detectBackendImpl: () => 'cuda'
  })
  runtimes.push(runtime)
  const config = new ConfigStore({ configFile: join(dataDir, 'config.json') } as AppPaths)
  const folder = (name: string): string => join(root, 'app', name)
  const paths = {
    root: join(root, 'app'),
    dataDir,
    tempImagesDir: folder('temp_images'),
    tempVideosDir: folder('temp_videos'),
    mediaToolsDir: folder('media_tools')
  } as AppPaths
  const ctx = { localEnhancer: runtime, paths, config } as unknown as IpcContext
  registerLocalEnhancer(ctx)
  return ctx
}
async function call<T>(channel: string, input?: unknown): Promise<T> {
  const handler = ipc.handlers.get(channel)
  if (handler === undefined) throw new Error(`no handler for ${channel}`)
  return (await handler({ sender: {} }, input)) as T
}
const apiReads = (): string[] => fake.requests.map((one) => one.path).filter((path) => path.startsWith('/api/models'))

beforeEach(async () => {
  root = mkdtempSync(join(tmpdir(), 'apa-hub-ipc-'))
  ipc.browser.length = 0
  await writeOwnModel(join(root, 'made.gguf'))
  const body = readFileSync(join(root, 'made.gguf'))
  fake = await startFakeLlama({
    files: [{ repository: REPOSITORY, revision: REVISION, path: 'q4/lantern-Q4_K_M.gguf', body }],
    repositories: [
      { id: REPOSITORY, revision: REVISION, downloads: 5, tags: ['license:mit'] },
      { id: 'lamps/Whisper-GGUF', revision: REVISION, pipelineTag: 'automatic-speech-recognition' },
      { id: 'lamps/Closed-GGUF', revision: REVISION, gated: 'manual' }
    ]
  })
})
afterEach(async () => {
  for (const runtime of runtimes.splice(0)) await runtime.dispose()
  await fake.close()
  rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

describe('what the channels take', () => {
  it('a repository by its name, and nothing that is an address or a path', () => {
    const { localEnhancerHubRepositoryActionSchema: schema } = shared
    expect(schema.safeParse({ repository: REPOSITORY }).success).toBe(true)
    for (const repository of ['https://huggingface.co/a/b', '../a', 'a/b/c', 'C:\\a', 'a', 'a/b?x', '']) {
      expect(schema.safeParse({ repository }).success).toBe(false)
    }
    expect(schema.safeParse({ repository: REPOSITORY, revision: REVISION }).success).toBe(false)
  })
  it('a choice and a model by the ids MAIN gave', () => {
    const { localEnhancerHubDownloadActionSchema: choice, localEnhancerHubModelActionSchema: model } = shared
    expect(choice.safeParse({ repository: REPOSITORY, choiceId: '0'.repeat(16) }).success).toBe(true)
    for (const extra of [{ path: 'x.gguf' }, { sha256: '0'.repeat(64) }, { url: 'https://x' }]) {
      expect(choice.safeParse({ repository: REPOSITORY, choiceId: '0'.repeat(16), ...extra }).success).toBe(false)
    }
    expect(choice.safeParse({ repository: REPOSITORY, choiceId: 'q4/lantern.gguf' }).success).toBe(false)
    expect(model.safeParse({ modelId: OWN }).success).toBe(true)
    for (const modelId of ['gemma4_e4b', 'C:\\x.gguf', 'own:x']) expect(model.safeParse({ modelId }).success).toBe(false)
  })
})

describe('the search over the bridge', () => {
  it('asks nothing until the user searches, then finds, opens, downloads and deletes', async () => {
    const ctx = setup()
    await call(IPC.localEnhancerModelList)
    expect(apiReads()).toEqual([])
    expect(await call(IPC.localEnhancerHubSearch, { words: '   ', sort: 'downloads' })).toMatchObject({ results: [], more: false })
    expect(apiReads()).toEqual([])

    const page = await call(IPC.localEnhancerHubSearch, { words: 'lamps', sort: 'downloads' })
    expect(page).toEqual({
      words: 'lamps',
      sort: 'downloads',
      results: [{ repository: REPOSITORY, downloads: 5, likes: 0, updatedAt: '2026-12-01T00:00:00.000Z', licence: 'mit' }],
      leftOut: 1,
      more: false
    })
    const repository = await call<Repository>(IPC.localEnhancerHubRepository, { repository: REPOSITORY })
    expect(repository.choices).toEqual([
      expect.objectContaining({ name: 'lantern-Q4_K_M', quantisation: 'Q4_K_M', parts: 1, cardFit: 'unknown', roomFits: true, inList: null, downloadId: null })
    ])
    const result = await call<DownloadResult>(IPC.localEnhancerHubDownload, { repository: REPOSITORY, choiceId: repository.choices[0]!.choiceId })
    expect(result.changed).toBe(false)
    const id = result.modelId!
    await localEnhancerDownloads(ctx).settled()
    const list = await call<ModelList>(IPC.localEnhancerModelList)
    expect(list.hub).toEqual([
      expect.objectContaining({ id, repository: REPOSITORY, name: 'lantern-Q4_K_M', licence: 'mit', state: 'downloaded', projector: false, problem: null, failure: null })
    ])
    expect(list.own.files).toEqual([expect.objectContaining({ id, folderKind: 'downloaded' })])
    // On this computer, as every picker and the load's question read it.
    expect(await call(IPC.localEnhancerInstallState)).toMatchObject({ downloadedModelIds: [id] })
    // Nothing that crossed names a place, a commit or a hash.
    for (const crossed of [page, repository, result, list]) {
      expect(JSON.stringify({ ...(crossed as object), own: undefined, view: undefined })).not.toMatch(/https?:|huggingface|[0-9a-f]{40}|\.gguf|hugging_face/u)
    }
    expect((await call<Repository>(IPC.localEnhancerHubRepository, { repository: REPOSITORY })).choices[0]!.downloadId).toBe(id)
    // A choice of such a model does not leave this computer with the settings.
    expect(isMachineBoundProviderValue('local_enhancer', 'selected_models', [id])).toBe(true)

    expect((await call<ModelList>(IPC.localEnhancerHubDelete, { modelId: id })).hub).toEqual([])
    expect((await call<ModelList>(IPC.localEnhancerModelList)).own.files).toEqual([])
  })

  it('answers with the drive’s room as it is now, and the list follows it', async () => {
    const ctx = setup()
    const free = vi.spyOn(ctx.localEnhancer, 'modelsDriveFree').mockResolvedValue(1000)
    expect((await call<ModelList>(IPC.localEnhancerModelList)).freeBytes).toBe(1000)
    free.mockResolvedValue(10 ** 12)
    expect((await call<Repository>(IPC.localEnhancerHubRepository, { repository: REPOSITORY })).choices[0]!.roomFits).toBe(true)
    // What a push carries from now on, with no new reading of the drive.
    expect((await localEnhancerModelListView(ctx, { readSpace: false })).freeBytes).toBe(10 ** 12)
  })

  it('reads a pasted link as its repository, sent as words', async () => {
    setup()
    await call(IPC.localEnhancerHubSearch, { words: `https://huggingface.co/${REPOSITORY}/tree/main`, sort: 'updated' })
    expect(new URL(apiReads()[0]!, 'http://x').searchParams.get('search')).toBe(REPOSITORY)
  })

  it('refuses a file of the user’s own to every channel that writes', async () => {
    const ctx = setup()
    const mine = join(root, 'mine')
    mkdirSync(mine)
    await writeOwnModel(join(mine, 'mine.gguf'))
    ctx.config.mutate((config) => {
      config.providers['local_enhancer']!.local_enhancer_own_folders = [mine]
    })
    await localEnhancerOwnFiles(ctx).refresh()
    const [file] = (await call<ModelList>(IPC.localEnhancerModelList)).own.files
    expect(file?.folderKind).toBe('added')
    for (const channel of [IPC.localEnhancerHubDelete, IPC.localEnhancerHubCancel, IPC.localEnhancerHubResume]) {
      await expect(call(channel, { modelId: file!.id })).rejects.toThrow(LOCAL_ENHANCER_OWN_FILE_SENTENCES.notTheApps)
    }
    expect(existsSync(join(mine, 'mine.gguf'))).toBe(true)
  })

  it('opens a page only at the address MAIN builds, and none in a test launch', async () => {
    const ctx = setup()
    expect(await call(IPC.localEnhancerHubOpenPage, { repository: REPOSITORY })).toEqual({ opened: false })
    expect(ipc.browser).toEqual([])
    ctx.openPage = async (url) => {
      ipc.browser.push(url)
    }
    expect(await call(IPC.localEnhancerHubOpenPage, { repository: REPOSITORY })).toEqual({ opened: true })
    expect(ipc.browser).toEqual([`https://huggingface.co/${REPOSITORY}`])
  })

  it('refuses every read under a test data root with no fake', async () => {
    setup('off')
    await expect(call(IPC.localEnhancerHubSearch, { words: 'x', sort: 'downloads' })).rejects.toThrow(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
    await expect(call(IPC.localEnhancerHubRepository, { repository: REPOSITORY })).rejects.toThrow(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
    expect(fake.requests).toEqual([])
  })
})
