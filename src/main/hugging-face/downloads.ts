import { createHash } from 'node:crypto'
import { lstatSync, readFileSync, readdirSync, statSync } from 'node:fs'
import { lstat, mkdir, realpath, rm, rmdir } from 'node:fs/promises'
import { join } from 'node:path'
import { HUB_RECORD_FILE, HUB_RECORD_MAX_BYTES, hubRecordPin, parseHubRecord, type HubRecord } from '@shared/hugging-face-models'
import type { LocalEnhancerModelBook, LocalEnhancerModelFile } from '@shared/local-enhancer-models'
import { LOCAL_ENHANCER_HUB_FOLDER } from '@shared/local-enhancer-own-files'
import { writeFileAtomically } from '../atomic-write'
import { localEnhancerWriteProblem, type LocalEnhancerIsolation } from '../local-enhancer-isolation'
import { localEnhancerOwnFileIdOf } from '../local-enhancer-own-files'

/**
 * The models the user chose on Hugging Face, as MAIN keeps them: one folder per choice under the storage
 * root, `models\hugging_face\<16 hex>\`, with the record of the choice (`HUB_RECORD_FILE`) beside its files.
 *
 * **The record is what makes a file the app's.** It is written before the first byte, names every file with its size
 * and sha256 at a pinned commit, and is what a download, a resume and a Delete go by; a folder whose record does not
 * read, or does not belong in it, is left alone, and so is any file a record does not name. The user's own folders are
 * still only read (`LocalEnhancerOwnFiles`).
 *
 * A model here has an own file's id (`own:<16 hex>`, the hash of its place), known from the moment it is chosen, so
 * once it is complete every part of the app that runs a GGUF file by its header runs it with nothing new to learn.
 */

export interface HubDownload {
  readonly id: string
  /** `hugging_face/<16 hex>`, under the storage root's `models\`. */
  readonly folder: string
  readonly record: HubRecord
}

/** The most choices the app keeps track of. */
export const HUB_DOWNLOADS_MAX = 300
/** Windows' limit for a path, where a program does not ask for more (llama-server does not). */
const PATH_MAX_CHARS = 259

export const HUB_DOWNLOAD_SENTENCES = {
  pathTooLong: 'That file’s name is too long for the folder the models are kept in. Choose a shorter folder in the settings, or another model.',
  tooMany: 'Too many models from Hugging Face are on this computer already. Delete one first.',
  recordNotWritten: 'The model’s folder could not be written. Check that its drive is connected and has room, then try again.',
  recordHeld: 'The model’s files are deleted, but its folder could not be: another program may be using it. Close it and delete the model again.'
} as const

/** The folder of a choice: a hash of what was chosen, so the same choice is always the same folder. */
export function hubRecordFolder(record: Pick<HubRecord, 'repository' | 'revision' | 'files'>): string {
  const text = `apa-hub\n${record.repository}\n${record.revision}\n${record.files[0]?.path ?? ''}`
  return createHash('sha256').update(text).digest('hex').slice(0, 16)
}

export interface HubDownloadsOptions {
  readonly policy: LocalEnhancerIsolation
  /** The storage root's `models\` now (it can move). */
  readonly modelsRoot: () => string
}

export class HubDownloads {
  private known: { readonly root: string; readonly items: Map<string, HubDownload> } | null = null

  constructor(private readonly options: HubDownloadsOptions) {}

  /** Every choice with a record that reads, in the order they are named; read from the disk once per storage root. */
  list(): readonly HubDownload[] {
    return [...this.items().values()]
  }

  get(id: string): HubDownload | null {
    return this.items().get(id) ?? null
  }

  /** Reads the folders again at the next question (the model list was opened: the user may have moved them). */
  reload(): void {
    this.known = null
  }

  private items(): Map<string, HubDownload> {
    const root = this.options.modelsRoot()
    if (this.known?.root !== root) this.known = { root, items: this.read(root) }
    return this.known.items
  }

  private read(root: string): Map<string, HubDownload> {
    const items = new Map<string, HubDownload>()
    if (this.options.policy.mode === 'off') return items
    let names: string[]
    try {
      names = readdirSync(join(root, LOCAL_ENHANCER_HUB_FOLDER), { withFileTypes: true })
        .filter((one) => one.isDirectory() && /^[0-9a-f]{16}$/u.test(one.name))
        .map((one) => one.name)
        .slice(0, HUB_DOWNLOADS_MAX)
    } catch {
      return items
    }
    const read: HubDownload[] = []
    for (const name of names) {
      try {
        const path = join(root, LOCAL_ENHANCER_HUB_FOLDER, name, HUB_RECORD_FILE)
        const info = lstatSync(path)
        if (!info.isFile() || info.size > HUB_RECORD_MAX_BYTES) continue
        const record = parseHubRecord(readFileSync(path, 'utf8'))
        // A record that names another choice than its folder's is not one the app wrote there.
        if (record !== null && hubRecordFolder(record) === name) read.push(this.download(root, record))
      } catch {
        // No record, or one that cannot be read: not the app's to touch.
      }
    }
    read.sort((a, b) => a.record.name.localeCompare(b.record.name, 'en') || (a.id < b.id ? -1 : 1))
    for (const one of read) items.set(one.id, one)
    return items
  }

  private download(root: string, record: HubRecord): HubDownload {
    const name = hubRecordFolder(record)
    const first = record.files[0]?.name ?? ''
    return {
      id: localEnhancerOwnFileIdOf(join(root, LOCAL_ENHANCER_HUB_FOLDER, name, first)),
      folder: `${LOCAL_ENHANCER_HUB_FOLDER}/${name}`,
      record
    }
  }

  /** Writes a choice down, before anything of it is fetched. The same choice again is the one already there. */
  async add(record: HubRecord): Promise<HubDownload> {
    const root = this.options.modelsRoot()
    const made = this.download(root, record)
    if (this.get(made.id) !== null) return this.get(made.id) ?? made
    if (this.items().size >= HUB_DOWNLOADS_MAX) throw new Error(HUB_DOWNLOAD_SENTENCES.tooMany)
    const folder = join(root, made.folder)
    if (record.files.some((file) => `${join(folder, file.name)}.part`.length > PATH_MAX_CHARS)) {
      throw new Error(HUB_DOWNLOAD_SENTENCES.pathTooLong)
    }
    await this.write(folder, record)
    this.reload()
    return this.get(made.id) ?? made
  }

  /**
   * Makes sure the record of a choice is on the disk before anything of it is fetched: a folder the user removed while
   * the app was open takes its record with it, and files in a folder with none are nobody's.
   */
  async keep(id: string): Promise<void> {
    const item = this.get(id)
    if (item === null) return
    const folder = join(this.options.modelsRoot(), item.folder)
    const here = await lstat(join(folder, HUB_RECORD_FILE)).catch(() => null)
    if (here?.isFile() !== true) await this.write(folder, item.record)
  }

  private async write(folder: string, record: HubRecord): Promise<void> {
    const path = join(folder, HUB_RECORD_FILE)
    const problem = localEnhancerWriteProblem(this.options.policy, path)
    if (problem !== null) throw new Error(problem)
    const text = `${JSON.stringify(record, null, 2)}\n`
    try {
      // Never one the app would not read back: its files could then be neither resumed nor deleted.
      if (parseHubRecord(text) === null) throw new Error('not a record')
      await mkdir(folder, { recursive: true })
      await writeFileAtomically(path, text)
    } catch (error) {
      throw new Error(HUB_DOWNLOAD_SENTENCES.recordNotWritten, { cause: error })
    }
  }

  /**
   * Takes a choice's record away once its files are gone (the runtime's Delete), then its folder when nothing is left
   * in it. Never through a link.
   */
  async forget(id: string): Promise<void> {
    const item = this.get(id)
    if (item === null) return
    const root = this.options.modelsRoot()
    const folder = join(root, item.folder)
    const path = join(folder, HUB_RECORD_FILE)
    if (localEnhancerWriteProblem(this.options.policy, path) !== null) return
    const real = await realpath(folder).catch(() => null)
    const expected = await realpath(root).catch(() => null)
    const info = await lstat(path).catch(() => null)
    if (real !== null && expected !== null && real === join(expected, item.folder) && info?.isFile() === true) {
      try {
        await rm(path, { force: true })
      } catch (error) {
        throw new Error(HUB_DOWNLOAD_SENTENCES.recordHeld, { cause: error })
      }
      await rmdir(folder).catch(() => undefined)
    }
    this.reload()
  }

  /** Whether every file of a choice is here at its pinned size, each a file of its own and no link. */
  complete(item: HubDownload): boolean {
    const folder = join(this.options.modelsRoot(), item.folder)
    return item.record.files.every((file) => {
      try {
        const path = join(folder, file.name)
        return lstatSync(path).isFile() && statSync(path).size === file.size
      } catch {
        return false
      }
    })
  }

  /**
   * The choices as the runtime's downloads, disk checks and Delete read a model: the same book a catalogue is, by own
   * ids. How one is launched is never read from here: that is its header's to say.
   */
  readonly book: LocalEnhancerModelBook = {
    revision: null,
    models: [],
    ids: [],
    entry: () => null,
    model: (id) => {
      const item = this.get(id)
      if (item === null) return null
      return {
        id,
        label: item.record.name,
        supportsImage: false,
        supportsVideo: false,
        supportsThinking: false,
        supportsThinkingToggle: false,
        contextLength: 0,
        description: '',
        status: 'current',
        legacy: false,
        downloadable: true,
        totalBytes: item.record.files.reduce((sum, file) => sum + file.size, 0),
        memoryGb: null,
        minBuild: '',
        tested: false,
        supportsAudio: false,
        reasoningEfforts: []
      }
    },
    launch: () => null,
    files: (id): readonly LocalEnhancerModelFile[] => {
      const item = this.get(id)
      if (item === null) return []
      return item.record.files.map((file) => ({ folder: item.folder, name: file.name, pin: hubRecordPin(item.record, file), legacy: false }))
    }
  }
}
