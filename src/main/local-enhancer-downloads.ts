import { LOCAL_ENHANCER_LABEL } from '@shared/config'
import { GenerationCancelledError, isCancel } from './providers/errors'
import {
  LOCAL_ENHANCER_DELETE_SENTENCES,
  LOCAL_ENHANCER_DOWNLOAD_SENTENCES,
  localEnhancerDownloadFailure,
  type LocalEnhancerRuntime
} from './local-enhancer'
import { LOCAL_ENHANCER_UNLISTED_MODEL } from './local-enhancer-models'

export { localEnhancerHasRoom } from '@shared/local-enhancer-models'

/**
 * Built-in AI · Text's model downloads from the model list, on sd.cpp's queue rule:
 *
 * - **One at a time.** Another asked for meanwhile waits its turn, first in, first out, in memory only: a quit, or a
 *   storage move, empties the queue and nothing resumes by itself (a part stays, and the next download resumes it).
 *   The same model is never queued twice. Cancel takes a waiting model out, or stops the running one, and the next
 *   starts; a failure or a cancel never stops the queue.
 * - **Checked as every download is**: the runtime's own `downloadModel`, from the pinned revision, held to the
 *   pinned size and sha256 before the rename, refused before anything is fetched when the drive lacks room.
 * - **One writer per part.** Each model waits until no load or install is under way (`whenIdle`), and while it runs a
 *   load that would fetch a file is refused by the runtime. It never touches the runtime's status line or its
 *   requests, so Chat goes on with a model already loaded.
 * - **Delete** removes only that model's own files (`deleteModelFiles`), refused while the model is held by the
 *   server, downloading or waiting.
 * - **A model chosen on Hugging Face** goes through the same queue under its own id, its files named by its
 *   record (`LocalEnhancerRuntime.bookOf`).
 */

/** How often a running download's bytes are pushed to the model list, at most. */
export const LOCAL_ENHANCER_DOWNLOAD_PUSH_MS = 250

/** One model the queue holds. */
export interface LocalEnhancerQueuedDownload {
  readonly id: string
  readonly state: 'downloading' | 'waiting'
  /** The bytes of the model here so far (the running one; 0 while waiting). */
  readonly receivedBytes: number
  /** A finished file is being checked against its sha256. */
  readonly checking: boolean
}

export interface LocalEnhancerDownloadsSnapshot {
  readonly queue: readonly LocalEnhancerQueuedDownload[]
  /** The app's sentence for the last download of a model that failed this launch (cleared by a new try). */
  readonly failures: Readonly<Record<string, string>>
  readonly deleting: string | null
}

export interface LocalEnhancerDownloadsOptions {
  readonly runtime: LocalEnhancerRuntime
  /** Called on every change of the queue (at most every `LOCAL_ENHANCER_DOWNLOAD_PUSH_MS` while bytes arrive). */
  readonly onChange?: (reason: 'progress' | 'settled') => void
  readonly now?: () => number
  /** A model's files changed on the disk (all here now, or deleted), before the change is pushed. */
  readonly onFiles?: (id: string) => Promise<void>
}

interface Running {
  readonly id: string
  readonly controller: AbortController
  receivedBytes: number
  checking: boolean
}

/** The app's sentence for a model the queue already holds. */
export function localEnhancerAlreadyQueuedSentence(name: string): string {
  return `${name} is already downloading or waiting its turn.`
}

export class LocalEnhancerModelDownloads {
  private readonly waiting: string[] = []
  private running: Running | null = null
  private deletingId: string | null = null
  private readonly failures = new Map<string, string>()
  private pumping: Promise<void> | null = null
  private lastPush = 0
  private readonly runtime: LocalEnhancerRuntime
  private readonly onChange: (reason: 'progress' | 'settled') => void
  private readonly now: () => number
  private readonly onFiles: (id: string) => Promise<void>

  constructor(options: LocalEnhancerDownloadsOptions) {
    this.runtime = options.runtime
    this.onChange = options.onChange ?? ((): void => undefined)
    this.now = options.now ?? ((): number => Date.now())
    this.onFiles = async (id) => {
      await options.onFiles?.(id).catch(() => undefined)
    }
  }

  /** Whether a download runs or waits, or a delete runs: the storage root does not move under any of them. */
  get busy(): boolean {
    return this.running !== null || this.waiting.length > 0 || this.deletingId !== null
  }

  /** Whether `id` is downloading or waiting its turn. */
  holds(id: string): boolean {
    return this.running?.id === id || this.waiting.includes(id)
  }

  snapshot(): LocalEnhancerDownloadsSnapshot {
    const queue: LocalEnhancerQueuedDownload[] = []
    if (this.running !== null) {
      queue.push({
        id: this.running.id,
        state: 'downloading',
        receivedBytes: this.running.receivedBytes,
        checking: this.running.checking
      })
    }
    for (const id of this.waiting) queue.push({ id, state: 'waiting', receivedBytes: 0, checking: false })
    return { queue, failures: Object.fromEntries(this.failures), deleting: this.deletingId }
  }

  /**
   * Queues `id` behind the one that runs; resolves once it is queued (never waits for the bytes). Refused, in the
   * app's words, for a model the catalogue in use does not list, one that can no longer be downloaded, and one the
   * queue already holds.
   */
  download(id: string): void {
    const book = this.runtime.bookOf(id)
    const model = book.model(id)
    if (model === null || book.files(id).length === 0) throw new Error(LOCAL_ENHANCER_UNLISTED_MODEL)
    if (!model.downloadable) throw new Error(LOCAL_ENHANCER_DOWNLOAD_SENTENCES.notDownloadable(model.label))
    if (this.holds(id)) throw new Error(localEnhancerAlreadyQueuedSentence(model.label))
    if (this.deletingId === id) throw new Error(`${model.label} is being deleted. Try again once it is gone.`)
    this.failures.delete(id)
    this.waiting.push(id)
    this.onChange('settled')
    this.pump()
  }

  /** Takes a waiting model out, or stops the running one (its part stays, to be resumed). */
  cancel(id: string): void {
    const at = this.waiting.indexOf(id)
    if (at >= 0) {
      this.waiting.splice(at, 1)
      this.onChange('settled')
      return
    }
    if (this.running?.id === id) {
      this.running.controller.abort(new GenerationCancelledError(`${LOCAL_ENHANCER_LABEL} download cancelled`))
    }
  }

  /** Empties the queue and stops the running download: a quit, a storage move, the domain going away. */
  cancelAll(): void {
    const hadWaiting = this.waiting.length > 0
    this.waiting.length = 0
    this.running?.controller.abort(new GenerationCancelledError(`${LOCAL_ENHANCER_LABEL} download cancelled`))
    if (hadWaiting) this.onChange('settled')
  }

  /** Resolves when nothing runs any more (a test, and the quit, wait for it). */
  async settled(): Promise<void> {
    while (this.pumping !== null) await this.pumping
  }

  /**
   * Deletes `id`'s own files. Refused while it downloads or waits, while the server holds it, and while another
   * delete runs. Resolves to the files and bytes removed.
   */
  async delete(id: string): Promise<{ readonly files: number; readonly bytes: number }> {
    const book = this.runtime.bookOf(id)
    const model = book.model(id)
    if (model === null || book.files(id).length === 0) throw new Error(LOCAL_ENHANCER_UNLISTED_MODEL)
    if (this.running?.id === id) throw new Error(LOCAL_ENHANCER_DELETE_SENTENCES.downloading(model.label))
    if (this.waiting.includes(id)) throw new Error(LOCAL_ENHANCER_DELETE_SENTENCES.waiting(model.label))
    if (this.deletingId !== null) throw new Error('A model is being deleted already. Try again in a moment.')
    this.deletingId = id
    this.onChange('settled')
    try {
      const removed = await this.runtime.deleteModelFiles(id)
      this.failures.delete(id)
      return removed
    } finally {
      // Also after one that stopped halfway: a model that lacks a file is no longer offered.
      await this.onFiles(id)
      this.deletingId = null
      this.onChange('settled')
    }
  }

  private pump(): void {
    if (this.pumping !== null) return
    this.pumping = (async () => {
      try {
        while (this.waiting.length > 0) {
          // A load or the install may be fetching a file this model needs: wait for it to end first.
          await this.runtime.whenIdle()
          while (this.deletingId !== null) await new Promise((resolve) => setTimeout(resolve, 50))
          if (this.runtime.preparing) continue
          const id = this.waiting.shift()
          if (id === undefined) break
          await this.runOne(id)
        }
      } finally {
        this.pumping = null
      }
    })()
  }

  private async runOne(id: string): Promise<void> {
    const running: Running = { id, controller: new AbortController(), receivedBytes: 0, checking: false }
    this.running = running
    this.onChange('settled')
    try {
      await this.runtime.downloadModel(id, running.controller.signal, {
        // The queue reports in bytes; the runtime's line stays the runtime's own.
        emit: () => undefined,
        bytes: (received) => {
          running.receivedBytes = received
          running.checking = false
          this.push()
        },
        checking: () => {
          running.checking = true
          this.onChange('progress')
        }
      })
      this.failures.delete(id)
      await this.onFiles(id)
    } catch (error) {
      if (!isCancel(error) && !running.controller.signal.aborted) {
        this.failures.set(id, localEnhancerDownloadFailure(error))
      }
    } finally {
      this.running = null
      this.onChange('settled')
    }
  }

  /** A progress push, at most every `LOCAL_ENHANCER_DOWNLOAD_PUSH_MS`. */
  private push(): void {
    const now = this.now()
    if (now - this.lastPush < LOCAL_ENHANCER_DOWNLOAD_PUSH_MS) return
    this.lastPush = now
    this.onChange('progress')
  }
}
