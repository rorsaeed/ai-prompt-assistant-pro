import { createHash } from 'node:crypto'
import {
  classifyGguf,
  ggufOwnFileLaunch,
  pairGgufProjectors,
  type GgufFolderFile,
  type GgufHeaderResult
} from '@shared/gguf-models'
import {
  HUB_RECORD_SCHEMA,
  planHubRepository,
  type HubChoice,
  type HubPinnedFile,
  type HubRecord,
  type HubSort
} from '@shared/hugging-face-models'
import type { HubDownload, HubDownloads } from './downloads'
import { HubError, type HubListing, type HubRepository, type HuggingFaceHub } from './hub'

/**
 * The search of the model list, as MAIN holds it: the last search and where its next page starts, the last
 * repository opened, and the step from a choice to a download. The renderer sends words, a repository's name and the id
 * of a choice it was shown; the commit, the paths, the sizes and the hashes stay here.
 *
 * **A choice** (`choose`) reads the repository again, so what is pinned is the commit that stands when the user
 * chooses; when the file is no longer the one that was shown, nothing is downloaded and the new list is answered. Then
 * the file's own header is read by ranges: a file that is no chat model is refused before gigabytes of it arrive, and
 * its projector is picked by the headers (`pairGgufProjectors`), never by a name, since a projector of another family
 * answers wrongly in silence. Only then is the choice written down.
 */

export const HUB_CHOICE_SENTENCES = {
  changed: 'The files in that repository changed since they were shown. This is what it holds now: choose again.',
  gone: 'Open the repository again to choose a file from it.',
  busy: 'Another model is being checked. Wait for it, or stop it.',
  notChat: 'That file cannot be chatted with: it is an embedding model, a part of another model, or has no chat template.',
  unreadable: 'That file is not a GGUF file the app can read.',
  otherParts: 'That model’s parts do not belong together, so it cannot be loaded.'
} as const

export interface HubShownChoice extends HubChoice {
  readonly choiceId: string
}

export interface HubShownRepository {
  readonly listing: HubListing
  readonly choices: readonly HubShownChoice[]
  readonly projectors: readonly HubPinnedFile[]
  readonly leftOut: number
  /** Models left out because Hugging Face's scan marks a file of theirs. */
  readonly unsafe: number
}

export interface HubSearchPage {
  readonly words: string
  readonly sort: HubSort
  readonly results: readonly HubListing[]
  readonly leftOut: number
  readonly more: boolean
}

export type HubChosen =
  | { readonly kind: 'chosen'; readonly download: HubDownload }
  | { readonly kind: 'changed'; readonly repository: HubShownRepository }

/** The most projectors whose headers are read for one choice. */
const MAX_PROJECTORS_READ = 8

function choiceIdOf(repository: string, choice: HubChoice): string {
  const hashes = choice.files.map((file) => file.sha256).join('\n')
  return createHash('sha256').update(`apa-hub-choice\n${repository}\n${choice.path}\n${hashes}`).digest('hex').slice(0, 16)
}

function shown(repository: HubRepository): HubShownRepository {
  const plan = planHubRepository(repository.files)
  const safe = plan.choices.filter((choice) => choice.files.every((file) => !repository.unsafe.has(file.path)))
  return {
    listing: {
      repository: repository.repository,
      downloads: repository.downloads,
      likes: repository.likes,
      updatedAt: repository.updatedAt,
      licence: repository.licence
    },
    choices: safe.map((choice) => ({ ...choice, choiceId: choiceIdOf(repository.repository, choice) })),
    projectors: plan.projectors.filter((file) => !repository.unsafe.has(file.path)),
    leftOut: plan.leftOut,
    unsafe: plan.choices.length - safe.length
  }
}

export class HubSearch {
  private last: { readonly words: string; readonly sort: HubSort; cursor: string | null } | null = null
  private opened: HubShownRepository | null = null
  private reading: AbortController | null = null
  private choosing: AbortController | null = null

  constructor(
    private readonly hub: HuggingFaceHub,
    private readonly downloads: HubDownloads
  ) {}

  /** A new search. One still being read is stopped: the last asked is the one answered. */
  search(words: string, sort: HubSort): Promise<HubSearchPage> {
    return this.read(async (signal) => {
      const page = await this.hub.search(words, sort, null, signal)
      this.last = { words, sort, cursor: page.cursor }
      return { words, sort, results: page.results, leftOut: page.leftOut, more: page.cursor !== null }
    })
  }

  /** The repository opened last, as it was shown. */
  shown(): HubShownRepository | null {
    return this.opened
  }

  /** The next page of the last search. */
  more(): Promise<HubSearchPage> {
    const last = this.last
    return this.read(async (signal) => {
      if (last === null || last.cursor === null) return { words: last?.words ?? '', sort: last?.sort ?? 'downloads', results: [], leftOut: 0, more: false }
      const page = await this.hub.search(last.words, last.sort, last.cursor, signal)
      if (this.last === last) last.cursor = page.cursor
      return { words: last.words, sort: last.sort, results: page.results, leftOut: page.leftOut, more: page.cursor !== null }
    })
  }

  /** The models of one repository, as it is now. */
  open(repository: string): Promise<HubShownRepository> {
    return this.read(async (signal) => {
      this.opened = shown(await this.hub.repository(repository, signal))
      return this.opened
    })
  }

  /** From a choice of the repository opened last to its record (class comment). The download is the caller's to queue. */
  async choose(repository: string, choiceId: string): Promise<HubChosen> {
    if (this.choosing !== null) throw new HubError(HUB_CHOICE_SENTENCES.busy)
    const before = this.opened?.listing.repository === repository ? this.opened.choices.find((one) => one.choiceId === choiceId) : undefined
    if (before === undefined) throw new HubError(HUB_CHOICE_SENTENCES.gone)
    const controller = new AbortController()
    this.choosing = controller
    try {
      const { signal } = controller
      const current = await this.hub.repository(repository, signal)
      const now = shown(current)
      const choice = now.choices.find((one) => one.choiceId === choiceId)
      if (choice === undefined) {
        // Only while it is the one open: the user may be looking at another by now.
        if (this.opened?.listing.repository === repository) this.opened = now
        return { kind: 'changed', repository: now }
      }
      // These very files again: the download there is goes on, and nothing is read or written twice.
      const same = this.sameAs(choice)
      if (same !== null) return { kind: 'chosen', download: same }
      const projector = await this.check(current, choice, now.projectors, signal)
      signal.throwIfAborted()
      const record: HubRecord = {
        schema: HUB_RECORD_SCHEMA,
        repository: current.repository,
        revision: current.revision,
        name: choice.name,
        quantisation: choice.quantisation,
        licence: current.licence,
        files: [
          ...choice.files.map((file) => ({ role: 'model' as const, ...file })),
          ...(projector === null ? [] : [{ role: 'mmproj' as const, ...projector }])
        ]
      }
      return { kind: 'chosen', download: await this.downloads.add(record) }
    } finally {
      this.choosing = null
    }
  }

  /** The download of these very files, when they were chosen before (whatever commit they were pinned at). */
  sameAs(choice: HubChoice): HubDownload | null {
    const wanted = choice.files.map((file) => file.sha256).join()
    return (
      this.downloads
        .list()
        .find((one) => one.record.files.filter((file) => file.role === 'model').map((file) => file.sha256).join() === wanted) ?? null
    )
  }

  /** Stops what is being read and the check of a choice: the search was left. A download goes on. */
  stop(): void {
    const reason = new HubStopped()
    this.reading?.abort(reason)
    this.choosing?.abort(reason)
  }

  /** The projector a choice is downloaded with, or null; a file that is no chat model is refused here. */
  private async check(
    repository: HubRepository,
    choice: HubChoice,
    projectors: readonly HubPinnedFile[],
    signal: AbortSignal
  ): Promise<HubPinnedFile | null> {
    const first = choice.files[0]
    if (first === undefined) throw new HubError(HUB_CHOICE_SENTENCES.gone)
    const read = (file: HubPinnedFile, kind: 'model' | 'projector'): Promise<GgufHeaderResult> =>
      this.hub.header(repository.repository, repository.revision, file, kind, signal)
    const header = await read(first, 'model')
    if (!header.ok) throw new HubError(HUB_CHOICE_SENTENCES.unreadable)
    const facts = classifyGguf(header.header)
    if (ggufOwnFileLaunch(facts) === null) throw new HubError(HUB_CHOICE_SENTENCES.notChat)
    if ((facts.split?.count ?? 1) !== choice.files.length) throw new HubError(HUB_CHOICE_SENTENCES.otherParts)
    const beside: GgufFolderFile[] = [{ fileName: first.name, facts }]
    const byName = new Map<string, HubPinnedFile>()
    for (const projector of projectors.slice(0, MAX_PROJECTORS_READ)) {
      // Two of one name in two folders: they could not both be kept beside the model.
      if (byName.has(projector.name) || choice.files.some((file) => file.name.toLowerCase() === projector.name.toLowerCase())) continue
      const its = await read(projector, 'projector')
      if (!its.ok) continue
      byName.set(projector.name, projector)
      beside.push({ fileName: projector.name, facts: classifyGguf(its.header) })
    }
    const pairing = pairGgufProjectors(beside).get(first.name)
    return pairing?.projector == null ? null : (byName.get(pairing.projector) ?? null)
  }

  private async read<T>(work: (signal: AbortSignal) => Promise<T>): Promise<T> {
    this.reading?.abort(new HubStopped())
    const controller = new AbortController()
    this.reading = controller
    try {
      return await work(controller.signal)
    } finally {
      if (this.reading === controller) this.reading = null
    }
  }
}

/** A read the user left or replaced: nothing to say about it. */
export class HubStopped extends Error {
  constructor() {
    super('Stopped.')
  }
}
