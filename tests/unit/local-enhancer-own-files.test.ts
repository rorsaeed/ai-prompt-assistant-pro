import { mkdirSync, mkdtempSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join, relative, isAbsolute, resolve } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { LOCAL_ENHANCER_OWN_FILE_SENTENCES, LOCAL_ENHANCER_OWN_FILES_FOLDER } from '../../src/shared/local-enhancer-own-files'
import type { GgufHeaderResult } from '../../src/shared/gguf-models'
import { readGgufHeader } from '../../src/main/gguf-header'
import type { LocalEnhancerIsolation } from '../../src/main/local-enhancer-isolation'
import {
  LocalEnhancerOwnFiles,
  localEnhancerOwnFileIdOf,
  localEnhancerOwnFolderIdOf,
  type LocalEnhancerOwnFilesOptions
} from '../../src/main/local-enhancer-own-files'
import { localEnhancerModelProblem } from '../../src/main/local-enhancer-models'
import { writeOwnModel, writeOwnProjector } from '../fixtures/local-enhancer/own-gguf'

/**
 * the user's own GGUF files in MAIN — the folders in their order, the walk's bounds and links, the header
 * cache, the opaque ids, the refusals of a folder to add, the checks a load makes, and a recorder proving nothing is
 * written, renamed or deleted under any folder the list reads. Everything lives in this test's own temp folder; LM
 * Studio's lookup is given a synthetic home, so no test reads this computer's LM Studio.
 */

// ── Every write of the file system, recorded ─────────────────

const recorder = vi.hoisted(() => ({ on: false, paths: [] as string[] }))

vi.mock('node:fs/promises', async (importOriginal) => {
  const actual = await importOriginal<typeof import('node:fs/promises')>()
  const record =
    <A extends unknown[], R>(fn: (...args: A) => R, at: readonly number[] = [0]) =>
    (...args: A): R => {
      if (recorder.on) for (const index of at) recorder.paths.push(String(args[index]))
      return fn(...args)
    }
  const open = (...args: Parameters<typeof actual.open>): ReturnType<typeof actual.open> => {
    const flags = String(args[1] ?? 'r')
    if (recorder.on && /[wa+]/u.test(flags)) recorder.paths.push(String(args[0]))
    return actual.open(...args)
  }
  return {
    ...actual,
    default: actual,
    open,
    writeFile: record(actual.writeFile),
    appendFile: record(actual.appendFile),
    mkdir: record(actual.mkdir),
    mkdtemp: record(actual.mkdtemp),
    rm: record(actual.rm),
    rmdir: record(actual.rmdir),
    unlink: record(actual.unlink),
    rename: record(actual.rename, [0, 1]),
    copyFile: record(actual.copyFile, [1]),
    cp: record(actual.cp, [1]),
    truncate: record(actual.truncate),
    utimes: record(actual.utimes),
    chmod: record(actual.chmod),
    symlink: record(actual.symlink, [1]),
    link: record(actual.link, [1])
  }
})

let scratch: string
let dataRoot: string
let storageRoot: string
let home: string

const REAL: LocalEnhancerIsolation = { mode: 'real' }

function list(overrides: Partial<LocalEnhancerOwnFilesOptions> & { folders?: string[]; lmStudio?: boolean } = {}): LocalEnhancerOwnFiles {
  const { folders = [], lmStudio = true, ...rest } = overrides
  return new LocalEnhancerOwnFiles({
    policy: REAL,
    storageRoot: () => storageRoot,
    dataRoot: () => dataRoot,
    dataFolders: () => [join(dataRoot, 'data'), join(dataRoot, 'generated_images')],
    settings: () => ({ folders, lmStudio }),
    home,
    ...rest
  })
}

function inside(root: string, path: string): boolean {
  const rel = relative(resolve(root), resolve(path))
  return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel))
}

beforeEach(() => {
  scratch = mkdtempSync(join(tmpdir(), 'apa-own-files-'))
  dataRoot = join(scratch, 'appdata')
  storageRoot = join(scratch, 'storage')
  home = join(scratch, 'home')
  for (const folder of [dataRoot, join(dataRoot, 'data'), storageRoot, home]) mkdirSync(folder, { recursive: true })
  recorder.on = false
  recorder.paths = []
})

afterEach(() => {
  recorder.on = false
  rmSync(scratch, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 })
})

async function modelFolder(name: string, files: { model?: string; projector?: string } = {}): Promise<string> {
  const folder = join(scratch, name)
  mkdirSync(folder, { recursive: true })
  await writeOwnModel(join(folder, files.model ?? 'lantern-4b.Q4_K_M.gguf'))
  if (files.projector !== undefined) await writeOwnProjector(join(folder, files.projector))
  return folder
}

it('says that a walk began and that it ended, so a folder that is slow to answer is seen being read', async () => {
  const seen: boolean[] = []
  const files: LocalEnhancerOwnFiles = list({ onChange: () => seen.push(files.view().walking) })
  await files.refresh()
  expect(seen).toEqual([true, false])
})

describe('the folders, in their order', () => {
  it('reads the app’s own folder, then the added folders in order, then LM Studio’s (from its settings)', async () => {
    const first = await modelFolder('first')
    const second = await modelFolder('second', { model: 'second.gguf' })
    const lmstudio = join(scratch, 'lm-models')
    mkdirSync(join(lmstudio, 'publisher', 'repository'), { recursive: true })
    await writeOwnModel(join(lmstudio, 'publisher', 'repository', 'gemma.gguf'), { architecture: 'gemma4', name: 'Gemma Test' })
    mkdirSync(join(home, '.lmstudio'), { recursive: true })
    writeFileSync(join(home, '.lmstudio', 'settings.json'), JSON.stringify({ downloadsFolder: lmstudio }))
    const appFolder = join(storageRoot, 'models', LOCAL_ENHANCER_OWN_FILES_FOLDER)
    mkdirSync(appFolder, { recursive: true })
    await writeOwnModel(join(appFolder, 'mine.gguf'), { name: 'Mine' })

    const own = list({ folders: [first, second] })
    await own.current()
    const view = own.view()
    expect(view.folders.map((folder) => folder.kind)).toEqual(['app', 'added', 'added', 'lmstudio'])
    expect(view.folders.map((folder) => folder.where)).toEqual([appFolder, first, second, lmstudio])
    expect(view.folders.every((folder) => folder.state === 'ready' && folder.models === 1)).toBe(true)
    expect(view.files.map((file) => file.name)).toEqual(['Mine', 'Test Lantern 4B', 'Test Lantern 4B', 'Gemma Test'])
    expect(view.files.map((file) => file.folderKind)).toEqual(['app', 'added', 'added', 'lmstudio'])
    // Folder ids: the app's and LM Studio's are fixed wherever they are; an added one is its place.
    expect(view.folders[0]!.id).toBe(localEnhancerOwnFolderIdOf('app', null))
    expect(view.folders[3]!.id).toBe(localEnhancerOwnFolderIdOf('lmstudio', null))
    expect(view.folders[1]!.id).toBe(localEnhancerOwnFolderIdOf('added', first))
  })

  it('falls back to LM Studio’s default folder, says when LM Studio is not found, and reads nothing of it when off', async () => {
    const fallback = join(home, '.lmstudio', 'models', 'p', 'r')
    mkdirSync(fallback, { recursive: true })
    await writeOwnModel(join(fallback, 'fallback.gguf'))
    // A settings file naming a folder that is not there: the default folder is read.
    writeFileSync(join(home, '.lmstudio', 'settings.json'), JSON.stringify({ downloadsFolder: join(scratch, 'nowhere') }))
    const read = vi.fn(readGgufHeader)
    const on = list({ readHeader: read })
    await on.current()
    expect(on.view().folders.at(-1)).toMatchObject({ kind: 'lmstudio', state: 'ready', where: join(home, '.lmstudio', 'models'), models: 1 })

    const off = list({ lmStudio: false, readHeader: read })
    read.mockClear()
    await off.current()
    expect(off.view().folders.at(-1)).toMatchObject({ kind: 'lmstudio', state: 'off', where: null, models: 0 })
    expect(off.view().files).toEqual([])
    expect(read).not.toHaveBeenCalled()

    rmSync(join(home, '.lmstudio'), { recursive: true, force: true })
    const missing = list()
    await missing.current()
    expect(missing.view().folders.at(-1)).toMatchObject({ kind: 'lmstudio', state: 'notFound', where: null })
  })

  it('never looks for LM Studio under a test hook, whatever the home holds', async () => {
    mkdirSync(join(home, '.lmstudio', 'models', 'p', 'r'), { recursive: true })
    await writeOwnModel(join(home, '.lmstudio', 'models', 'p', 'r', 'x.gguf'))
    for (const policy of [
      { mode: 'fake', origin: 'http://127.0.0.1:1', dataRoot: scratch },
      { mode: 'off', dataRoot: scratch }
    ] as const) {
      const own = list({ policy })
      await own.current()
      expect(own.view().folders.at(-1)).toMatchObject({ kind: 'lmstudio', state: 'notFound' })
      expect(own.view().files).toEqual([])
    }
  })

  it('shows an added folder that is gone as gone, never dropping it, and the app’s folder not made yet', async () => {
    const gone = join(scratch, 'was-here')
    const own = list({ folders: [gone] })
    await own.current()
    expect(own.view().folders.map((folder) => [folder.kind, folder.state])).toEqual([
      ['app', 'notMade'],
      ['added', 'gone'],
      ['lmstudio', 'notFound']
    ])
  })

  it('under a test hook, walks only inside the test’s own folder', async () => {
    const outside = mkdtempSync(join(tmpdir(), 'apa-own-outside-'))
    try {
      await writeOwnModel(join(outside, 'outside.gguf'))
      const insideFolder = await modelFolder('inside')
      const read = vi.fn(readGgufHeader)
      const own = list({ policy: { mode: 'fake', origin: 'http://127.0.0.1:1', dataRoot: scratch }, folders: [outside, insideFolder], readHeader: read })
      await own.current()
      expect(own.view().folders.map((folder) => folder.state)).toEqual(['notMade', 'unreadable', 'ready', 'notFound'])
      expect(read.mock.calls.every(([path]) => inside(scratch, path))).toBe(true)
      expect(await own.addFolderProblem(outside)).toBe(LOCAL_ENHANCER_OWN_FILE_SENTENCES.testEnvironment)
    } finally {
      rmSync(outside, { recursive: true, force: true })
    }
  })
})

describe('the walk', () => {
  it('goes to its depth, says when it stopped short, and keeps to its file count', async () => {
    const root = join(scratch, 'deep')
    const deep = join(root, 'a', 'b', 'c')
    mkdirSync(deep, { recursive: true })
    await writeOwnModel(join(root, 'a', 'shallow.gguf'))
    await writeOwnModel(join(deep, 'deep.gguf'))
    const shallow = list({ folders: [root], lmStudio: false, limits: { maxDepth: 2 } })
    await shallow.current()
    expect(shallow.view().files.map((file) => file.fileName)).toEqual(['shallow.gguf'])
    expect(shallow.view().folders[1]).toMatchObject({ state: 'ready', truncated: true })

    const many = join(scratch, 'many')
    mkdirSync(many)
    for (let index = 0; index < 5; index += 1) await writeOwnModel(join(many, `m${index}.gguf`))
    const counted = list({ folders: [many], lmStudio: false, limits: { maxGguf: 3 } })
    await counted.current()
    expect(counted.view().files).toHaveLength(3)
    expect(counted.view().folders[1]).toMatchObject({ models: 3, truncated: true })
  })

  it('follows no link (or junction) that leaves the folder, and lists a file once when one stays inside', async () => {
    const root = join(scratch, 'linked')
    mkdirSync(join(root, 'real'), { recursive: true })
    await writeOwnModel(join(root, 'real', 'here.gguf'))
    const elsewhere = await modelFolder('elsewhere', { model: 'elsewhere.gguf' })
    symlinkSync(elsewhere, join(root, 'out'), 'junction')
    symlinkSync(join(root, 'real'), join(root, 'again'), 'junction')
    const own = list({ folders: [root], lmStudio: false })
    await own.current()
    expect(own.view().files.map((file) => file.fileName)).toEqual(['here.gguf'])
  })

  it('never enters the storage root or the app’s data root from a folder that holds them', async () => {
    const parent = scratch
    mkdirSync(join(storageRoot, 'models', 'Some_Catalogue_Folder'), { recursive: true })
    await writeOwnModel(join(storageRoot, 'models', 'Some_Catalogue_Folder', 'catalogue.gguf'))
    mkdirSync(join(dataRoot, 'agent_inputs'), { recursive: true })
    await writeOwnModel(join(dataRoot, 'agent_inputs', 'attached.gguf'))
    await modelFolder('mine', { model: 'mine.gguf' })
    const own = list({ folders: [parent], lmStudio: false })
    await own.current()
    expect(own.view().files.map((file) => file.fileName)).toEqual(['mine.gguf'])
  })

  it('never enters the storage root or the app’s data root through a junction that is the folder itself or leads to its parent', async () => {
    mkdirSync(join(storageRoot, 'models', 'Some_Catalogue_Folder'), { recursive: true })
    await writeOwnModel(join(storageRoot, 'models', 'Some_Catalogue_Folder', 'catalogue.gguf'))
    mkdirSync(join(storageRoot, 'models', 'sdcpp', 'text_encoders'), { recursive: true })
    await writeOwnModel(join(storageRoot, 'models', 'sdcpp', 'text_encoders', 'enc.gguf'))
    mkdirSync(join(dataRoot, 'agent_inputs'), { recursive: true })
    await writeOwnModel(join(dataRoot, 'agent_inputs', 'attached.gguf'))
    await modelFolder('mine', { model: 'mine.gguf' })
    const toModels = join(scratch, 'link-models')
    const toData = join(scratch, 'link-data')
    const toParent = join(home, 'link-parent')
    symlinkSync(join(storageRoot, 'models'), toModels, 'junction')
    symlinkSync(dataRoot, toData, 'junction')
    symlinkSync(scratch, toParent, 'junction')
    const own = list({ folders: [toModels, toData, toParent], lmStudio: false })
    await own.current()
    expect(own.view().files.map((file) => file.fileName)).toEqual(['mine.gguf'])
  })

  it('walks a folder of the user’s inside the data root, its subfolders included', async () => {
    const mine = join(dataRoot, 'my-models')
    mkdirSync(join(mine, 'publisher', 'repository'), { recursive: true })
    await writeOwnModel(join(mine, 'publisher', 'repository', 'nested.gguf'))
    const own = list({ folders: [mine], lmStudio: false })
    await own.current()
    expect(own.view().files.map((file) => file.fileName)).toEqual(['nested.gguf'])
  })

  it('reads a header once while the file stays as it was, and again when it changed', async () => {
    const folder = await modelFolder('cached', { projector: 'mmproj-lantern.gguf' })
    const read = vi.fn(readGgufHeader)
    const own = list({ folders: [folder], lmStudio: false, readHeader: read })
    await own.current()
    expect(read).toHaveBeenCalledTimes(2)
    await own.refresh()
    expect(read).toHaveBeenCalledTimes(2)
    const model = join(folder, 'lantern-4b.Q4_K_M.gguf')
    await writeOwnModel(model, { name: 'Lantern Renamed', padBytes: 512 })
    await own.refresh()
    expect(read).toHaveBeenCalledTimes(3)
    expect(read.mock.calls.at(-1)?.[0]).toBe(model)
    expect(own.view().files[0]?.name).toBe('Lantern Renamed')
  })

  it('tries a file it could not open again at the next walk, though the file did not change', async () => {
    const folder = await modelFolder('locked')
    let locked = true
    const read = vi.fn((path: string): Promise<GgufHeaderResult> =>
      locked ? Promise.resolve({ ok: false, refusal: 'unreadable', bytesRead: 0 }) : readGgufHeader(path)
    )
    const own = list({ folders: [folder], lmStudio: false, readHeader: read })
    await own.current()
    expect(own.view().files).toEqual([])
    expect(own.view().folders.find((entry) => entry.kind === 'added')?.problems[0]?.line).toBe('could not be opened.')
    // Another program let it go: Refresh finds it.
    locked = false
    await own.refresh()
    expect(own.view().files.map((file) => file.name)).toEqual(['Test Lantern 4B'])
    expect(read).toHaveBeenCalledTimes(2)
  })

  it('never lists a file with an empty name, whatever its own name was made of', async () => {
    const folder = await modelFolder('hidden-name')
    await writeOwnModel(join(folder, '\u200b\u202e.gguf'), { name: '\u200b' })
    const own = list({ folders: [folder], lmStudio: false })
    await own.current()
    expect(own.view().files.map((file) => file.name).sort()).toEqual(['.gguf', 'Test Lantern 4B'])
  })

  it('offers a language model with its projector and the launch facts, and names what it does not offer', async () => {
    const folder = await modelFolder('mixed', { projector: 'lantern.BF16-mmproj.gguf' })
    await writeOwnModel(join(folder, 'no-template.gguf'), { template: null })
    writeFileSync(join(folder, 'broken.gguf'), Buffer.from('GGUF'))
    writeFileSync(join(folder, 'not-gguf.gguf'), Buffer.from('this is no model at all'))
    const own = list({ folders: [folder], lmStudio: false })
    await own.current()
    const view = own.view()
    expect(view.files).toHaveLength(1)
    expect(view.files[0]).toMatchObject({
      name: 'Test Lantern 4B',
      fileName: 'lantern-4b.Q4_K_M.gguf',
      architecture: 'qwen35',
      quantisation: 'Q4_K_M',
      trainedContext: 131_072,
      contextLength: 32_768,
      projector: true,
      pairing: 'paired',
      thinkingSwitch: true,
      parts: 1,
      confirmed: null
    })
    const launch = own.listed(view.files[0]!.id)
    expect(launch).toMatchObject({ name: 'Test Lantern 4B', contextLength: 32_768 })
    expect(basename(launch!.modelPath)).toBe('lantern-4b.Q4_K_M.gguf')
    expect(basename(launch!.projectorPath ?? '')).toBe('lantern.BF16-mmproj.gguf')
    expect(view.folders[1]).toMatchObject({ models: 1, skipped: 1 })
    expect(Object.fromEntries(view.folders[1]!.problems.map((problem) => [problem.fileName, problem.line]))).toEqual({
      'broken.gguf': 'ends before its header does (an unfinished download?).',
      'no-template.gguf': 'has no chat template, so it cannot be chatted with.',
      'not-gguf.gguf': 'is not a GGUF file.'
    })
  })

  it('never pairs a projector from another folder', async () => {
    const models = await modelFolder('models-only')
    mkdirSync(join(scratch, 'projectors'), { recursive: true })
    await writeOwnProjector(join(scratch, 'projectors', 'mmproj.gguf'))
    const own = list({ folders: [models, join(scratch, 'projectors')], lmStudio: false })
    await own.current()
    expect(own.view().files).toHaveLength(1)
    expect(own.view().files[0]).toMatchObject({ projector: false, pairing: 'none' })
    expect(own.listed(own.view().files[0]!.id)?.projectorPath).toBeNull()
  })
})

describe('ids', () => {
  it('are own:<16 hex>, stable across launches, never holding the path, and one per file across folders', async () => {
    const folder = await modelFolder('stable')
    const first = list({ folders: [folder, folder], lmStudio: false })
    await first.current()
    const id = first.view().files[0]!.id
    expect(first.view().files).toHaveLength(1)
    expect(id).toMatch(/^own:[0-9a-f]{16}$/u)
    expect(id).toBe(localEnhancerOwnFileIdOf(join(folder, 'lantern-4b.Q4_K_M.gguf')))
    for (const piece of [folder, 'stable', 'lantern', 'gguf']) expect(id).not.toContain(piece)
    const again = list({ folders: [folder], lmStudio: false })
    await again.current()
    expect(again.view().files[0]!.id).toBe(id)
    expect(JSON.stringify(again.view().files)).not.toContain(folder)
  })

  it('are refused when MAIN does not list them, and when the file vanished or changed since it was listed', async () => {
    const folder = await modelFolder('checked', { projector: 'mmproj-x.gguf' })
    const own = list({ folders: [folder], lmStudio: false })
    expect(localEnhancerModelProblem('own:0123456789abcdef', undefined, own)).toBe(LOCAL_ENHANCER_OWN_FILE_SENTENCES.gone)
    expect(await own.prepare('own:0123456789abcdef')).toEqual({ ok: false, problem: LOCAL_ENHANCER_OWN_FILE_SENTENCES.gone })
    await own.current()
    const id = own.view().files[0]!.id
    expect(localEnhancerModelProblem(id, undefined, own)).toBeNull()
    expect(await own.prepare(id)).toMatchObject({ ok: true })

    const projector = join(folder, 'mmproj-x.gguf')
    utimesSync(projector, new Date(), new Date(Date.now() + 60_000))
    expect(await own.prepare(id)).toEqual({ ok: false, problem: LOCAL_ENHANCER_OWN_FILE_SENTENCES.changed('Test Lantern 4B') })
    rmSync(join(folder, 'lantern-4b.Q4_K_M.gguf'))
    expect(await own.prepare(id)).toEqual({ ok: false, problem: LOCAL_ENHANCER_OWN_FILE_SENTENCES.vanished('Test Lantern 4B') })
    await own.refresh()
    expect(own.listed(id)).toBeNull()
    expect(localEnhancerModelProblem(id, undefined, own)).toBe(LOCAL_ENHANCER_OWN_FILE_SENTENCES.gone)
  })

  it('keep the server’s confirmed facts while the file stays as listed, and drop them when it changed', async () => {
    const folder = await modelFolder('confirmed')
    const own = list({ folders: [folder], lmStudio: false })
    await own.current()
    const id = own.view().files[0]!.id
    own.confirm(id, { contextLength: 32_768, vision: false, audio: false, picturesOff: false })
    expect(own.view().files[0]!.confirmed).toEqual({ contextLength: 32_768, vision: false, audio: false, picturesOff: false })
    await writeOwnModel(join(folder, 'lantern-4b.Q4_K_M.gguf'), { padBytes: 1024 })
    await own.refresh()
    expect(own.view().files[0]!.confirmed).toBeNull()
  })
})

describe('adding a folder', () => {
  it('refuses the app’s data root and its folders, the storage root and anything in it, and a folder listed or inside one', async () => {
    const mine = await modelFolder('ok')
    const own = list({ folders: [mine] })
    await own.current()
    const sentences = LOCAL_ENHANCER_OWN_FILE_SENTENCES
    expect(await own.addFolderProblem(dataRoot)).toBe(sentences.dataRoot)
    expect(await own.addFolderProblem(join(dataRoot, 'data'))).toBe(sentences.dataRoot)
    mkdirSync(join(dataRoot, 'data', 'deeper'), { recursive: true })
    expect(await own.addFolderProblem(join(dataRoot, 'data', 'deeper'))).toBe(sentences.dataRoot)
    expect(await own.addFolderProblem(storageRoot)).toBe(sentences.storageRoot)
    mkdirSync(join(storageRoot, 'models', 'sdcpp'), { recursive: true })
    expect(await own.addFolderProblem(join(storageRoot, 'models'))).toBe(sentences.storageRoot)
    expect(await own.addFolderProblem(join(storageRoot, 'models', 'sdcpp'))).toBe(sentences.storageRoot)
    expect(await own.addFolderProblem(mine)).toBe(sentences.alreadyListed)
    expect(await own.addFolderProblem(mine.toUpperCase())).toBe(sentences.alreadyListed)
    mkdirSync(join(mine, 'sub'))
    expect(await own.addFolderProblem(join(mine, 'sub'))).toBe(sentences.insideListed)
    expect(await own.addFolderProblem(join(scratch, 'missing'))).toBe(sentences.notAFolder)
    expect(await own.addFolderProblem('relative\\folder')).toBe(sentences.notAFolder)
    writeFileSync(join(scratch, 'a-file.txt'), 'x')
    expect(await own.addFolderProblem(join(scratch, 'a-file.txt'))).toBe(sentences.notAFolder)
    // A folder of the user's beside them (even inside the data root, outside the app's own folders) is taken.
    mkdirSync(join(dataRoot, 'my-models'))
    expect(await own.addFolderProblem(join(dataRoot, 'my-models'))).toBeNull()
    const sibling = await modelFolder('sibling')
    expect(await own.addFolderProblem(sibling)).toBeNull()
    // A junction is judged by where it leads, as well as by its own place.
    const toModels = join(scratch, 'link-models')
    symlinkSync(join(storageRoot, 'models'), toModels, 'junction')
    expect(await own.addFolderProblem(toModels)).toBe(sentences.storageRoot)
    const toData = join(scratch, 'link-data')
    symlinkSync(join(dataRoot, 'data'), toData, 'junction')
    expect(await own.addFolderProblem(toData)).toBe(sentences.dataRoot)
    const toDataRoot = join(scratch, 'link-data-root')
    symlinkSync(dataRoot, toDataRoot, 'junction')
    expect(await own.addFolderProblem(toDataRoot)).toBe(sentences.dataRoot)
    const toMine = join(scratch, 'link-mine')
    symlinkSync(mine, toMine, 'junction')
    expect(await own.addFolderProblem(toMine)).toBe(sentences.alreadyListed)
  })

  it('refuses to move the storage root onto, into or around a folder it reads, by its place or where it leads', async () => {
    const mine = await modelFolder(join('shelf', 'my-models'))
    const lmModels = join(home, '.lmstudio', 'models')
    mkdirSync(join(lmModels, 'publisher'), { recursive: true })
    const own = list({ folders: [mine] })
    const sentences = LOCAL_ENHANCER_OWN_FILE_SENTENCES
    // Never walked: the rule reads the settings, not the last walk.
    expect(await own.storageRootProblem(mine)).toBe(sentences.rootMeetsOwn)
    expect(await own.storageRootProblem(mine.toUpperCase())).toBe(sentences.rootMeetsOwn)
    expect(await own.storageRootProblem(join(mine, 'not', 'made', 'yet'))).toBe(sentences.rootMeetsOwn)
    expect(await own.storageRootProblem(join(scratch, 'shelf'))).toBe(sentences.rootMeetsOwn)
    // LM Studio's folder: itself, inside it, and its parent, whose `models` would be the app's own.
    expect(await own.storageRootProblem(lmModels)).toBe(sentences.rootMeetsLmStudio)
    expect(await own.storageRootProblem(join(lmModels, 'publisher'))).toBe(sentences.rootMeetsLmStudio)
    expect(await own.storageRootProblem(join(home, '.lmstudio'))).toBe(sentences.rootMeetsLmStudio)
    // A junction is judged by where it leads, for a folder not made yet under it too.
    const link = join(scratch, 'link')
    symlinkSync(mine, link, 'junction')
    expect(await own.storageRootProblem(link)).toBe(sentences.rootMeetsOwn)
    expect(await own.storageRootProblem(join(link, 'new', 'folder'))).toBe(sentences.rootMeetsOwn)
    // Beside them is fine, a name that only begins like theirs included; so is anywhere when nothing is read there.
    expect(await own.storageRootProblem(join(scratch, 'elsewhere'))).toBeNull()
    expect(await own.storageRootProblem(`${mine}-2`)).toBeNull()
    expect(await list({ folders: [], lmStudio: false }).storageRootProblem(lmModels)).toBeNull()
  })

  it('opens the app’s own folder (making it, under the storage root) and only folders that are listed and there', async () => {
    const mine = await modelFolder('openable')
    const own = list({ folders: [mine, join(scratch, 'gone-folder')] })
    await own.current()
    const appId = localEnhancerOwnFolderIdOf('app', null)
    expect(await own.folderToOpen(appId)).toBe(join(storageRoot, 'models', LOCAL_ENHANCER_OWN_FILES_FOLDER))
    expect(await own.folderToOpen(localEnhancerOwnFolderIdOf('added', mine))).toBe(mine)
    expect(await own.folderToOpen(localEnhancerOwnFolderIdOf('added', join(scratch, 'gone-folder')))).toBeNull()
    expect(await own.folderToOpen('0123456789abcdef')).toBeNull()
    expect(own.addedFolderOf(localEnhancerOwnFolderIdOf('added', mine))).toBe(mine)
    expect(own.addedFolderOf(appId)).toBeNull()
  })
})

describe('nothing is written under any folder it reads', () => {
  it('walks, refreshes, checks and confirms with no write, rename or delete under an added folder or LM Studio’s', async () => {
    const added = await modelFolder('recorded', { projector: 'mmproj-r.gguf' })
    mkdirSync(join(added, 'sub', 'deeper'), { recursive: true })
    await writeOwnModel(join(added, 'sub', 'deeper', 'second.gguf'), { architecture: 'gemma4' })
    writeFileSync(join(added, 'sub', 'broken.gguf'), Buffer.from('GGUF'))
    const lmstudio = join(scratch, 'lm-recorded')
    mkdirSync(join(lmstudio, 'pub', 'repo'), { recursive: true })
    await writeOwnModel(join(lmstudio, 'pub', 'repo', 'lm.gguf'))
    await writeOwnProjector(join(lmstudio, 'pub', 'repo', 'mmproj-lm.gguf'))
    mkdirSync(join(home, '.lmstudio'), { recursive: true })
    writeFileSync(join(home, '.lmstudio', 'settings.json'), JSON.stringify({ downloadsFolder: lmstudio }))

    recorder.on = true
    const own = list({ folders: [added] })
    await own.current()
    await own.refresh()
    for (const file of own.view().files) {
      expect((await own.prepare(file.id)).ok).toBe(true)
      own.confirm(file.id, { contextLength: 4096, vision: true, audio: false, picturesOff: false })
    }
    await own.addFolderProblem(join(added, 'sub'))
    await own.folderToOpen(localEnhancerOwnFolderIdOf('added', added))
    await own.folderToOpen(localEnhancerOwnFolderIdOf('lmstudio', null))
    recorder.on = false

    expect(own.view().files).toHaveLength(3)
    const underRoots = recorder.paths.filter((path) => [added, lmstudio, join(home, '.lmstudio')].some((root) => inside(root, path)))
    expect(underRoots).toEqual([])
    expect(recorder.paths).toEqual([])

    // The recorder does see a write: the one this module makes, the app's own folder, under the storage root.
    recorder.on = true
    await own.folderToOpen(localEnhancerOwnFolderIdOf('app', null))
    recorder.on = false
    expect(recorder.paths).toEqual([join(storageRoot, 'models', LOCAL_ENHANCER_OWN_FILES_FOLDER)])
  })
})

describe('the header reader is given only GGUF files of the folders', () => {
  it('reads nothing but `.gguf` files, case aside', async () => {
    const folder = join(scratch, 'kinds')
    mkdirSync(folder)
    await writeOwnModel(join(folder, 'UPPER.GGUF'))
    writeFileSync(join(folder, 'readme.txt'), 'not a model')
    writeFileSync(join(folder, 'model.safetensors'), 'not read')
    const read = vi.fn(async (path: string): Promise<GgufHeaderResult> => readGgufHeader(path))
    const own = list({ folders: [folder], lmStudio: false, readHeader: read })
    await own.current()
    expect(read.mock.calls.map(([path]) => basename(path))).toEqual(['UPPER.GGUF'])
    expect(own.view().files).toHaveLength(1)
  })
})
