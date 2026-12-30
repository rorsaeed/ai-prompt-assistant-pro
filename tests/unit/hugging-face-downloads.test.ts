import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, renameSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LLAMA_CPP_BUILD } from '@shared/local-enhancer'
import { HUB_RECORD_FILE, parseHubRecord } from '@shared/hugging-face-models'
import { HubDownloads, HUB_DOWNLOAD_SENTENCES, type HubDownload } from '../../src/main/hugging-face/downloads'
import { HUB_SENTENCES, HuggingFaceHub } from '../../src/main/hugging-face/hub'
import { HUB_CHOICE_SENTENCES, HubSearch, HubStopped } from '../../src/main/hugging-face/search'
import {
  LLAMA_BUILD_MARKER,
  LOCAL_ENHANCER_DELETE_SENTENCES,
  LOCAL_ENHANCER_DOWNLOAD_SENTENCES,
  LOCAL_ENHANCER_LAUNCH_SENTENCES,
  LocalEnhancerRuntime
} from '../../src/main/local-enhancer'
import { LocalEnhancerModelDownloads } from '../../src/main/local-enhancer-downloads'
import type { LocalEnhancerIsolation } from '../../src/main/local-enhancer-isolation'
import { LOCAL_ENHANCER_UNLISTED_MODEL } from '../../src/main/local-enhancer-models'
import { LocalEnhancerOwnFiles } from '../../src/main/local-enhancer-own-files'
import { startFakeLlama, type FakeHubRepository, type FakeLlama, type FakeLlamaFile } from '../fixtures/local-enhancer/fake-llama'
import { writeOwnModel, writeOwnProjector, type OwnModelSpec } from '../fixtures/local-enhancer/own-gguf'
import { bookOf, bundledLocalEnhancerCatalog } from './local-enhancer-test-catalog'

/**
 * a model chosen on Hugging Face, from the search to a loaded server and its Delete, against the fake: what is
 * pinned and written down first, what is refused before a byte, a download resumed after a restart, and a Delete that
 * never reaches a file no record names.
 */

const REPOSITORY = 'lamps/Lantern-GGUF'
const FIRST = 'a1'.repeat(20)
const SECOND = 'b2'.repeat(20)
const BOOK = bookOf(bundledLocalEnhancerCatalog())

let root: string
let dataRoot: string
let mine: string
let fake: FakeLlama
const runtimes: LocalEnhancerRuntime[] = []

interface Bench {
  readonly runtime: LocalEnhancerRuntime
  readonly downloads: HubDownloads
  readonly search: HubSearch
  readonly own: LocalEnhancerOwnFiles
  readonly queue: LocalEnhancerModelDownloads
}

/** A launch of the app over the same folders. */
function launch(free: number | null = null): Bench {
  const policy: LocalEnhancerIsolation = { mode: 'fake', origin: fake.url, dataRoot }
  const runtime = new LocalEnhancerRuntime({
    isolation: policy,
    env: {},
    workDir: join(dataRoot, 'media_tools'),
    tempRoot: join(dataRoot, 'temp'),
    readyTimeoutMs: 10_000,
    readyPollIntervalMs: 25,
    models: () => BOOK,
    driveSpaceImpl: () => Promise.resolve(free === null ? null : { free }),
    detectBackendImpl: () => 'cuda'
  })
  runtimes.push(runtime)
  const downloads = new HubDownloads({ policy, modelsRoot: () => runtime.modelsRoot })
  runtime.setHubDownloads(downloads)
  const own = new LocalEnhancerOwnFiles({
    policy,
    storageRoot: () => runtime.storageRoot,
    dataRoot: () => join(dataRoot, 'app'),
    dataFolders: () => [],
    settings: () => ({ folders: [mine], lmStudio: false }),
    home: join(root, 'home'),
    downloads: () =>
      downloads
        .list()
        .filter((item) => downloads.complete(item))
        .map((item) => ({ id: item.id, dir: join(runtime.modelsRoot, item.folder), files: item.record.files.map((file) => file.name), name: item.record.name }))
  })
  runtime.setOwnFiles(own)
  const llama = join(runtime.storageRoot, 'runtime', 'llama_cpp')
  mkdirSync(llama, { recursive: true })
  writeFileSync(join(llama, LLAMA_BUILD_MARKER), `${DEFAULT_LLAMA_CPP_BUILD}\n`)
  writeFileSync(join(llama, 'llama-server.exe'), 'a stub, not a program')
  const queue = new LocalEnhancerModelDownloads({ runtime, onFiles: () => own.refreshDownloads() })
  return { runtime, downloads, own, queue, search: new HubSearch(new HuggingFaceHub({ policy }), downloads) }
}

async function model(path: string, spec: OwnModelSpec = {}, revision = FIRST): Promise<FakeLlamaFile> {
  const file = join(root, 'made.gguf')
  await writeOwnModel(file, spec)
  return { repository: REPOSITORY, revision, path, body: readFileSync(file) }
}
async function projector(path: string, width = 2560, revision = FIRST): Promise<FakeLlamaFile> {
  const file = join(root, 'made.gguf')
  await writeOwnProjector(file, width)
  return { repository: REPOSITORY, revision, path, body: readFileSync(file) }
}
function offer(files: readonly FakeLlamaFile[], more: Partial<FakeHubRepository> = {}): void {
  fake.set({ files, repositories: [{ id: REPOSITORY, revision: FIRST, tags: ['license:mit'], ...more }] })
}
async function choose(bench: Bench, quantisation: string): Promise<HubDownload> {
  const shown = await bench.search.open(REPOSITORY)
  const choice = shown.choices.find((one) => one.quantisation === quantisation)
  if (choice === undefined) throw new Error(`no ${quantisation}`)
  const chosen = await bench.search.choose(REPOSITORY, choice.choiceId)
  if (chosen.kind !== 'chosen') throw new Error('changed')
  return chosen.download
}
async function download(bench: Bench, quantisation = 'Q4_K_M'): Promise<HubDownload> {
  const item = await choose(bench, quantisation)
  bench.queue.download(item.id)
  await bench.queue.settled()
  return item
}
const folderOf = (bench: Bench, item: HubDownload): string => join(bench.runtime.modelsRoot, item.folder)
const fileRequests = (): string[] => fake.requests.filter((one) => one.path.includes('/resolve/')).map((one) => one.path)

beforeEach(async () => {
  root = mkdtempSync(join(tmpdir(), 'apa-hub-dl-'))
  dataRoot = join(root, 'data-root')
  mine = join(dataRoot, 'mine')
  mkdirSync(mine, { recursive: true })
  fake = await startFakeLlama()
})
afterEach(async () => {
  for (const runtime of runtimes.splice(0)) await runtime.dispose()
  await fake.close()
  rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

describe('from a choice to a loaded model', () => {
  it('pins the commit, writes it down before the first byte, checks the file and runs it by its header', async () => {
    offer([await model('lantern-Q4_K_M.gguf'), await model('lantern-Q8_0.gguf', { padBytes: 900 }), await projector('mmproj-F16.gguf'), await projector('mmproj-other.gguf', 1111)])
    const bench = launch()
    const item = await choose(bench, 'Q4_K_M')
    const folder = folderOf(bench, item)
    // Written down, and nothing of it fetched yet but its header, by ranges.
    expect(readdirSync(folder)).toEqual([HUB_RECORD_FILE])
    expect(item.record).toMatchObject({ repository: REPOSITORY, revision: FIRST, name: 'lantern-Q4_K_M', quantisation: 'Q4_K_M', licence: 'mit' })
    // The projector its header fits, not the one of another width.
    expect(item.record.files.map((file) => [file.role, file.name])).toEqual([
      ['model', 'lantern-Q4_K_M.gguf'],
      ['mmproj', 'mmproj-F16.gguf']
    ])
    expect(item.id).toMatch(/^own:[0-9a-f]{16}$/u)
    expect(bench.runtime.modelDiskState(item.id)).toMatchObject({ files: 2, present: 0 })
    expect(bench.runtime.isModelDownloaded(item.id)).toBe(false)

    bench.queue.download(item.id)
    expect(bench.queue.holds(item.id)).toBe(true)
    await bench.queue.settled()
    expect(bench.queue.snapshot().failures).toEqual({})
    expect(bench.downloads.complete(item)).toBe(true)
    expect(fileRequests().every((path) => path.includes(`/resolve/${FIRST}/`))).toBe(true)

    // Listed as a file of the app's downloads, under the same id and the name it was chosen by.
    expect(bench.own.view().files).toEqual([
      expect.objectContaining({ id: item.id, name: 'lantern-Q4_K_M', folderKind: 'downloaded', projector: true, thinkingSwitch: true, contextLength: 32_768 })
    ])
    await bench.own.refresh()
    expect(bench.own.view().folders.map((one) => one.kind)).toEqual(['app', 'added', 'lmstudio'])
    expect(bench.runtime.isModelDownloaded(item.id)).toBe(true)

    // Downloading loaded nothing.
    expect(fake.launches).toHaveLength(0)
    await bench.runtime.loadModel(item.id)
    expect(bench.runtime.status()).toMatchObject({ state: 'running', loadedModelId: item.id })
    const { args } = fake.launches[0]!
    expect(args.slice(0, 4)).toEqual(['-m', join(folder, 'lantern-Q4_K_M.gguf'), '--mmproj', join(folder, 'mmproj-F16.gguf')])

    // In use, it is not deleted; unloaded, it is, record and folder with it.
    await expect(bench.queue.delete(item.id)).rejects.toThrow(LOCAL_ENHANCER_DELETE_SENTENCES.inUse('lantern-Q4_K_M'))
    await bench.runtime.unloadModel()
    await expect(bench.queue.delete(item.id)).resolves.toMatchObject({ files: 2 })
    expect(existsSync(folder)).toBe(false)
    expect(bench.downloads.list()).toEqual([])
    expect(bench.own.view().files).toEqual([])
  })

  it('downloads a split model as one, in llama.cpp’s own names', async () => {
    offer([
      await model('Q8/lantern-Q8_0-00001-of-00002.gguf', { split: { index: 0, count: 2 } }),
      await model('Q8/lantern-Q8_0-00002-of-00002.gguf', { split: { index: 1, count: 2 }, padBytes: 700 })
    ])
    const bench = launch()
    const item = await download(bench, 'Q8_0')
    expect(readdirSync(folderOf(bench, item)).sort()).toEqual([HUB_RECORD_FILE, 'lantern-Q8_0-00001-of-00002.gguf', 'lantern-Q8_0-00002-of-00002.gguf'])
    expect(bench.own.view().files[0]).toMatchObject({ id: item.id, parts: 2 })
  })

  it('tells two quantisations of one model apart', async () => {
    offer([await model('lantern-Q4_K_M.gguf'), await model('lantern-Q8_0.gguf', { padBytes: 900 })])
    const bench = launch()
    const [one, two] = [await download(bench, 'Q4_K_M'), await download(bench, 'Q8_0')]
    expect(one.id).not.toBe(two.id)
    expect(bench.own.view().files.map((file) => file.name).sort()).toEqual(['lantern-Q4_K_M', 'lantern-Q8_0'])
    // The same files chosen again are the download there is.
    expect((await choose(bench, 'Q4_K_M')).id).toBe(one.id)
    expect(bench.downloads.list()).toHaveLength(2)
  })
})

describe('refused before anything of it is kept', () => {
  it.each<[string, OwnModelSpec, string]>([
    ['with no chat template', { template: null }, HUB_CHOICE_SENTENCES.notChat],
    ['that is one part of another', { split: { index: 1, count: 2 } }, HUB_CHOICE_SENTENCES.notChat],
    ['whose header names parts that are not offered', { split: { index: 0, count: 3 } }, HUB_CHOICE_SENTENCES.otherParts]
  ])('a file %s', async (_what, spec, sentence) => {
    offer([await model('lantern-Q4_K_M.gguf', spec)])
    const bench = launch()
    await expect(choose(bench, 'Q4_K_M')).rejects.toThrow(sentence)
    expect(existsSync(join(bench.runtime.modelsRoot, 'hugging_face'))).toBe(false)
  })

  it('a file that is no GGUF, and one Hugging Face’s scan marks', async () => {
    offer([
      { repository: REPOSITORY, revision: FIRST, path: 'a-Q4_K_M.gguf', body: Buffer.from('not a model at all, only words') },
      await model('b-Q8_0.gguf')
    ], { unsafe: ['b-Q8_0.gguf'] })
    const bench = launch()
    await expect(choose(bench, 'Q4_K_M')).rejects.toThrow(HUB_CHOICE_SENTENCES.unreadable)
    const shown = await bench.search.open(REPOSITORY)
    expect(shown.unsafe).toBe(1)
    expect(shown.choices.map((one) => one.quantisation)).toEqual(['Q4_K_M'])
  })

  it('a choice MAIN never showed, or of a repository no longer open', async () => {
    offer([await model('lantern-Q4_K_M.gguf')])
    const bench = launch()
    await expect(bench.search.choose(REPOSITORY, '0'.repeat(16))).rejects.toThrow(HUB_CHOICE_SENTENCES.gone)
    await bench.search.open(REPOSITORY)
    await expect(bench.search.choose(REPOSITORY, '0'.repeat(16))).rejects.toThrow(HUB_CHOICE_SENTENCES.gone)
    await expect(bench.search.choose('other/Repo', '0'.repeat(16))).rejects.toThrow(HUB_CHOICE_SENTENCES.gone)
  })

  it('a repository that became gated since', async () => {
    offer([await model('lantern-Q4_K_M.gguf')])
    const bench = launch()
    const shown = await bench.search.open(REPOSITORY)
    offer([await model('lantern-Q4_K_M.gguf')], { gated: 'auto' })
    await expect(bench.search.choose(REPOSITORY, shown.choices[0]!.choiceId)).rejects.toThrow(HUB_SENTENCES.account)
  })

  it('a name too long for the folder', async () => {
    offer([await model(`${'x'.repeat(185)}-Q4_K_M.gguf`)])
    await expect(choose(launch(), 'Q4_K_M')).rejects.toThrow(HUB_DOWNLOAD_SENTENCES.pathTooLong)
  })
})

describe('a repository that moves', () => {
  it('pins the commit that stands when the file is chosen, when the file is still the same', async () => {
    const file = await model('lantern-Q4_K_M.gguf')
    offer([file])
    const bench = launch()
    const shown = await bench.search.open(REPOSITORY)
    offer([{ ...file, revision: SECOND }], { revision: SECOND })
    const chosen = await bench.search.choose(REPOSITORY, shown.choices[0]!.choiceId)
    expect(chosen).toMatchObject({ kind: 'chosen', download: { record: { revision: SECOND } } })
  })

  it('downloads nothing when the file is another now, and shows what is there', async () => {
    offer([await model('lantern-Q4_K_M.gguf')])
    const bench = launch()
    const shown = await bench.search.open(REPOSITORY)
    offer([await model('lantern-Q4_K_M.gguf', { padBytes: 999 }, SECOND)], { revision: SECOND })
    const chosen = await bench.search.choose(REPOSITORY, shown.choices[0]!.choiceId)
    if (chosen.kind !== 'changed') throw new Error('not changed')
    expect(chosen.repository.choices[0]!.choiceId).not.toBe(shown.choices[0]!.choiceId)
    expect(bench.downloads.list()).toEqual([])
    await expect(bench.search.choose(REPOSITORY, chosen.repository.choices[0]!.choiceId)).resolves.toMatchObject({ kind: 'chosen' })
  })

  it('goes on with the pinned commit after it, never with the newest', async () => {
    const file = await model('lantern-Q4_K_M.gguf')
    offer([file])
    const bench = launch()
    const item = await choose(bench, 'Q4_K_M')
    offer([file, await model('lantern-Q4_K_M.gguf', { padBytes: 5000 }, SECOND)], { revision: SECOND })
    bench.queue.download(item.id)
    await bench.queue.settled()
    expect(bench.downloads.complete(item)).toBe(true)
  })
})

describe('a download', () => {
  it('that was cancelled goes on after a restart, from where it stopped', async () => {
    offer([await model('lantern-Q4_K_M.gguf', { padBytes: 1024 * 1024 })])
    const bench = launch()
    const item = await choose(bench, 'Q4_K_M')
    fake.set({ chunkDelayMs: 40 })
    bench.queue.download(item.id)
    const deadline = Date.now() + 10_000
    while ((bench.queue.snapshot().queue[0]?.receivedBytes ?? 0) === 0 && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 5))
    bench.queue.cancel(item.id)
    await bench.queue.settled()
    expect(bench.downloads.complete(item)).toBe(false)
    expect(readdirSync(folderOf(bench, item)).sort()).toEqual([HUB_RECORD_FILE, 'lantern-Q4_K_M.gguf.part'])
    // Half a model is no model: not listed, not said to be broken either.
    await bench.own.refresh()
    expect(bench.own.view().files).toEqual([])

    fake.set({ chunkDelayMs: 0 })
    const again = launch()
    const [known] = again.downloads.list()
    expect(known).toEqual(item)
    expect(again.runtime.modelDiskState(item.id).bytesOnDisk).toBeGreaterThan(0)
    const before = fake.requests.length
    again.queue.download(item.id)
    await again.queue.settled()
    expect(fake.requests.slice(before).filter((one) => one.path.includes('/resolve/')).map((one) => one.headers['range'])).toEqual([expect.stringMatching(/^bytes=[1-9]\d*-$/u)])
    expect(again.own.view().files.map((file) => file.id)).toEqual([item.id])
  })

  it('whose bytes are not the declared ones is removed, and said', async () => {
    const good = await model('lantern-Q4_K_M.gguf')
    offer([good])
    const bench = launch()
    const item = await choose(bench, 'Q4_K_M')
    const wrong = Buffer.from(good.body)
    wrong[wrong.length - 1] = 1 + (wrong[wrong.length - 1] ?? 0)
    fake.set({ files: [{ ...good, body: wrong }] })
    const before = fileRequests().length
    bench.queue.download(item.id)
    await bench.queue.settled()
    expect(bench.queue.snapshot().failures[item.id]).toBe(LOCAL_ENHANCER_DOWNLOAD_SENTENCES.wrongHubHash('lantern-Q4_K_M.gguf'))
    expect(fileRequests()).toHaveLength(before + 1)
    expect(readdirSync(folderOf(bench, item))).toEqual([HUB_RECORD_FILE])
  })

  it('that is longer than declared is cut off and never retried; a refused one is not asked again', async () => {
    const good = await model('lantern-Q4_K_M.gguf')
    offer([good])
    const bench = launch()
    const item = await choose(bench, 'Q4_K_M')
    fake.set({ files: [{ ...good, body: Buffer.concat([good.body, Buffer.alloc(3 * 1024 * 1024)]) }] })
    let before = fileRequests().length
    bench.queue.download(item.id)
    await bench.queue.settled()
    expect(bench.queue.snapshot().failures[item.id]).toMatch(/^lantern-Q4_K_M\.gguf arrived with \d+ bytes, not the \d+ Hugging Face named/u)
    expect(fileRequests()).toHaveLength(before + 1)
    expect(readdirSync(folderOf(bench, item))).toEqual([HUB_RECORD_FILE])

    fake.set({ files: [] })
    before = fileRequests().length
    bench.queue.download(item.id)
    await bench.queue.settled()
    expect(bench.queue.snapshot().failures[item.id]).toBe('Failed to download lantern-Q4_K_M.gguf (404).')
    expect(fileRequests()).toHaveLength(before + 1)
  })

  it('is refused for want of room before its first byte', async () => {
    offer([await model('lantern-Q4_K_M.gguf')])
    const bench = launch(1000)
    const item = await choose(bench, 'Q4_K_M')
    const before = fileRequests().length
    bench.queue.download(item.id)
    await bench.queue.settled()
    expect(bench.queue.snapshot().failures[item.id]).toMatch(/^There is not enough room for lantern-Q4_K_M/u)
    expect(fileRequests()).toHaveLength(before)
  })
})

describe('a folder that went away', () => {
  it('gets its record back before a byte of a resumed download is written', async () => {
    offer([await model('lantern-Q4_K_M.gguf')])
    const bench = launch()
    const item = await choose(bench, 'Q4_K_M')
    rmSync(folderOf(bench, item), { recursive: true })
    bench.queue.download(item.id)
    await bench.queue.settled()
    expect(bench.queue.snapshot().failures).toEqual({})
    bench.downloads.reload()
    expect(bench.downloads.list()).toEqual([item])
    await bench.queue.delete(item.id)
    expect(existsSync(folderOf(bench, item))).toBe(false)
  })

  it('with its whole drive is not said to be deleted', async () => {
    offer([await model('lantern-Q4_K_M.gguf')])
    const bench = launch()
    const item = await download(bench)
    const away = `${bench.runtime.modelsRoot}-away`
    renameSync(bench.runtime.modelsRoot, away)
    await expect(bench.queue.delete(item.id)).rejects.toThrow(LOCAL_ENHANCER_DELETE_SENTENCES.noFolder)
    expect(bench.downloads.list()).toEqual([item])
    renameSync(away, bench.runtime.modelsRoot)
    await expect(bench.queue.delete(item.id)).resolves.toMatchObject({ files: 1 })
  })
})

describe('the user’s folders', () => {
  it('keep the files a walk found while a finished download was being looked at', async () => {
    await writeOwnModel(join(mine, 'mine.gguf'))
    offer([await model('lantern-Q4_K_M.gguf')])
    const bench = launch()
    let held: () => void = () => undefined
    const own = bench.own as unknown as { readHeader: (path: string) => Promise<unknown> }
    const read = own.readHeader
    own.readHeader = async (path) => {
      if (path.includes('hugging_face')) {
        await new Promise<void>((resolve) => {
          held = resolve
        })
      }
      return read(path)
    }
    const item = await choose(bench, 'Q4_K_M')
    bench.queue.download(item.id)
    const deadline = Date.now() + 10_000
    while (!bench.downloads.complete(item) && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 5))
    await new Promise((resolve) => setTimeout(resolve, 20))
    // The look at the download waits; a whole walk begins and ends meanwhile (its own read is let through).
    const release = held
    own.readHeader = read
    await bench.own.refresh()
    expect(bench.own.view().files).toHaveLength(2)
    release()
    await bench.queue.settled()
    expect(bench.own.view().files.map((file) => file.folderKind).sort()).toEqual(['added', 'downloaded'])
  })

  it('that do not answer hold neither the queue nor a Delete', async () => {
    offer([await model('lantern-Q4_K_M.gguf'), await model('lantern-Q8_0.gguf', { padBytes: 900 })])
    const bench = launch()
    // A walk that never ends: a drive that does not answer.
    vi.spyOn(bench.own as unknown as { walkRoot: () => Promise<never> }, 'walkRoot').mockReturnValue(new Promise<never>(() => undefined))
    void bench.own.refresh()
    const one = await download(bench, 'Q4_K_M')
    const two = await download(bench, 'Q8_0')
    expect(bench.queue.busy).toBe(false)
    expect(bench.own.view().files.map((file) => file.id).sort()).toEqual([one.id, two.id].sort())
    await bench.queue.delete(one.id)
    expect(bench.own.view().files.map((file) => file.id)).toEqual([two.id])
  })
})

describe('Delete', () => {
  it('that stopped halfway leaves nothing offered as a model', async () => {
    offer([await model('lantern-Q4_K_M.gguf'), await projector('mmproj-F16.gguf')])
    const bench = launch()
    const item = await download(bench)
    // The projector became a link: nothing is deleted through one.
    const path = join(folderOf(bench, item), 'mmproj-F16.gguf')
    rmSync(path)
    symlinkSync(mine, path, 'junction')
    await expect(bench.queue.delete(item.id)).rejects.toThrow(LOCAL_ENHANCER_DELETE_SENTENCES.outside)
    expect(bench.own.view().files).toEqual([])
    expect(bench.downloads.list()).toEqual([item])
  })

  it('takes only what the record names: a file put beside it stays, and so does its folder', async () => {
    offer([await model('lantern-Q4_K_M.gguf')])
    const bench = launch()
    const item = await download(bench)
    writeFileSync(join(folderOf(bench, item), 'notes.txt'), 'mine')
    await bench.queue.delete(item.id)
    expect(readdirSync(folderOf(bench, item))).toEqual(['notes.txt'])
    expect(bench.downloads.list()).toEqual([])
  })

  it('and a download never reach a file of the user’s own, though its id looks the same', async () => {
    await writeOwnModel(join(mine, 'mine.gguf'))
    const bench = launch()
    await bench.own.refresh()
    const [file] = bench.own.view().files
    expect(file?.id).toMatch(/^own:/u)
    await expect(bench.queue.delete(file!.id)).rejects.toThrow(LOCAL_ENHANCER_UNLISTED_MODEL)
    await expect(bench.runtime.deleteModelFiles(file!.id)).rejects.toThrow(LOCAL_ENHANCER_UNLISTED_MODEL)
    expect(() => bench.queue.download(file!.id)).toThrow(LOCAL_ENHANCER_UNLISTED_MODEL)
    expect(existsSync(join(mine, 'mine.gguf'))).toBe(true)
  })

  it('believes no record that is not the folder’s own, and no folder that is a link', async () => {
    offer([await model('lantern-Q4_K_M.gguf')])
    const bench = launch()
    const item = await download(bench)
    const folder = folderOf(bench, item)
    const text = readFileSync(join(folder, HUB_RECORD_FILE), 'utf8')
    const moved = join(bench.runtime.modelsRoot, 'hugging_face', '0123456789abcdef')
    mkdirSync(moved)
    writeFileSync(join(moved, HUB_RECORD_FILE), text)
    writeFileSync(join(folder, HUB_RECORD_FILE), text.replace('"lantern-Q4_K_M.gguf"', '"../../../mine.gguf"'))
    bench.downloads.reload()
    expect(bench.downloads.list()).toEqual([])
    // A junction in the folder's place: `readdir` says it is a link, so it is not read.
    writeFileSync(join(folder, HUB_RECORD_FILE), text)
    const elsewhere = join(root, 'elsewhere')
    mkdirSync(elsewhere)
    writeFileSync(join(elsewhere, HUB_RECORD_FILE), text)
    rmSync(folder, { recursive: true })
    symlinkSync(elsewhere, folder, 'junction')
    bench.downloads.reload()
    expect(bench.downloads.list()).toEqual([])
  })

  it('keeps a load of the same model out while it runs', async () => {
    offer([await model('lantern-Q4_K_M.gguf')])
    const bench = launch()
    const item = await download(bench)
    const deleting = bench.queue.delete(item.id)
    await expect(bench.runtime.loadModel(item.id)).rejects.toThrow()
    await deleting
    expect(fake.launches).toHaveLength(0)
  })
})

describe('the search in MAIN', () => {
  it('answers the last one asked, and stops what was left', async () => {
    offer([await model('lantern-Q4_K_M.gguf')])
    const bench = launch()
    const first = bench.search.search('lantern', 'downloads')
    const second = bench.search.search('lamps', 'trending')
    await expect(first).rejects.toBeInstanceOf(HubStopped)
    await expect(second).resolves.toMatchObject({ words: 'lamps', sort: 'trending', results: [{ repository: REPOSITORY }], more: false })
    const left = bench.search.open(REPOSITORY)
    bench.search.stop()
    await expect(left).rejects.toBeInstanceOf(HubStopped)
  })

  it('checks one choice at a time, and writes nothing down for one that was stopped', async () => {
    offer([await model('lantern-Q4_K_M.gguf')])
    const bench = launch()
    const shown = await bench.search.open(REPOSITORY)
    const id = shown.choices[0]!.choiceId
    const checking = bench.search.choose(REPOSITORY, id)
    await expect(bench.search.choose(REPOSITORY, id)).rejects.toThrow(HUB_CHOICE_SENTENCES.busy)
    bench.search.stop()
    await expect(checking).rejects.toBeInstanceOf(HubStopped)
    expect(bench.downloads.list()).toEqual([])
    // A repository opened meanwhile stays the open one when the checked one turns out to have changed.
    const other = 'lamps/Torch-GGUF'
    const file = await model('lantern-Q4_K_M.gguf', { padBytes: 999 })
    fake.set({ files: [file], repositories: [{ id: REPOSITORY, revision: FIRST }, { id: other, revision: FIRST }] })
    const late = bench.search.choose(REPOSITORY, id)
    await bench.search.open(other)
    await expect(late).resolves.toMatchObject({ kind: 'changed' })
    expect(bench.search.shown()?.listing.repository).toBe(other)
  })
})

it('a failed start of such a file says that llama.cpp may not know it', async () => {
  offer([await model('lantern-Q4_K_M.gguf')])
  const bench = launch()
  const item = await download(bench)
  fake.set({ fail: { launch: 'exit' } })
  await expect(bench.runtime.loadModel(item.id)).rejects.toThrow(LOCAL_ENHANCER_LAUNCH_SENTENCES.mayBeUnknown(DEFAULT_LLAMA_CPP_BUILD))
})

it('a record reads back exactly', async () => {
  offer([await model('lantern-Q4_K_M.gguf')])
  const bench = launch()
  const item = await choose(bench, 'Q4_K_M')
  expect(parseHubRecord(readFileSync(join(folderOf(bench, item), HUB_RECORD_FILE), 'utf8'))).toEqual(item.record)
})
