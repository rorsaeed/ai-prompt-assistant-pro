import { appendFileSync } from 'node:fs'
import { join } from 'node:path'
import { Notification } from 'electron'
import {
  NOTIFY_COLLAPSE_WINDOW_MS,
  TEST_NOTIFICATION_TEXT,
  WORK_KIND_ROUTES,
  collapsedNotificationText,
  notificationOpenSchema,
  workNotificationText,
  type NotificationOpen,
  type WorkKind,
  type WorkOutcome
} from '@shared/work-notifications'

/**
 * Notifications when long work finishes. While `notify_when_done` is on and the
 * main window is in the background (unfocused, minimised or hidden), each completion that a
 * caller reports becomes one Windows notification. Completions that land within
 * `NOTIFY_COLLAPSE_WINDOW_MS` of the first are told together ("3 tasks finished").
 *
 * The words are the app's own, chosen from the kind and the outcome alone: a caller cannot
 * pass text, so no prompt, file name, path or model reply reaches Windows' notification history.
 * A click restores and focuses the window and asks the renderer to open the tab the work belongs
 * to (and, for the agent, its conversation).
 *
 * Every notification goes through a `NotificationSink`. Under `APA_APP_DATA_ROOT` (every e2e
 * launch, every test bench) the sink records instead of showing: no test reaches the real
 * operating system.
 */

/** What one finished piece of work reports. No text: the words are chosen here. */
export interface WorkCompletion {
  readonly kind: WorkKind
  readonly outcome: WorkOutcome
  /** The agent conversation the work belongs to, opened on a click. */
  readonly conversationId?: string
}

/** One notification as the sink is asked to show it. */
export interface NotificationRequest {
  readonly kind: WorkKind | 'several' | 'test'
  readonly outcome: WorkOutcome
  readonly title: string
  readonly body: string
  readonly silent: boolean
}

export interface NotificationSink {
  /** False where the system has no notifications: nothing is shown and nothing breaks. */
  isSupported(): boolean
  show(request: NotificationRequest, onClick: () => void): void
}

/** The part of the main window the notifier uses. */
export interface NotifierWindow {
  isDestroyed(): boolean
  isFocused(): boolean
  isMinimized(): boolean
  isVisible(): boolean
  restore(): void
  show(): void
  focus(): void
}

export interface WorkNotifierOptions {
  /** The two keys, read when work finishes and again when the notification is shown. */
  readonly settings: () => { readonly notify_when_done: boolean; readonly notify_sound: boolean }
  /** The main window, or `null` while there is none (starting, quitting). */
  readonly window: () => NotifierWindow | null
  readonly sink: NotificationSink
  /** Sends the renderer the tab (and conversation) a clicked notification belongs to. */
  readonly open: (target: NotificationOpen) => void
  readonly setTimer?: (run: () => void, ms: number) => unknown
  readonly clearTimer?: (handle: unknown) => void
}

/** The one interface the completion points see. */
export interface WorkNotifierPort {
  workDone(completion: WorkCompletion): void
}

export class WorkNotifier implements WorkNotifierPort {
  private readonly options: WorkNotifierOptions
  private pending: WorkCompletion[] = []
  private timer: unknown = null

  constructor(options: WorkNotifierOptions) {
    this.options = options
  }

  /** Reports one finished piece of work. Shown only while enabled and in the background. */
  workDone(completion: WorkCompletion): void {
    if (!this.wanted()) return
    this.pending.push({
      kind: completion.kind,
      outcome: completion.outcome,
      ...(completion.conversationId === undefined ? {} : { conversationId: completion.conversationId })
    })
    if (this.timer !== null) return
    const setTimer = this.options.setTimer ?? ((run: () => void, ms: number) => setTimeout(run, ms))
    this.timer = setTimer(() => this.flush(), NOTIFY_COLLAPSE_WINDOW_MS)
  }

  /**
   * Shows the test notification now, whatever the window's state or the first switch, with the
   * sound switch applied. False when the system has no notifications.
   */
  test(): { shown: boolean } {
    const { sink } = this.options
    if (!sink.isSupported()) return { shown: false }
    sink.show(
      { kind: 'test', outcome: 'success', ...TEST_NOTIFICATION_TEXT, silent: !this.options.settings().notify_sound },
      () => this.focusWindow()
    )
    return { shown: true }
  }

  /** Drops what is waiting to be told (the app is quitting). */
  dispose(): void {
    if (this.timer !== null) (this.options.clearTimer ?? ((h) => clearTimeout(h as NodeJS.Timeout)))(this.timer)
    this.timer = null
    this.pending = []
  }

  private wanted(): boolean {
    if (!this.options.settings().notify_when_done) return false
    const win = this.options.window()
    if (win === null || win.isDestroyed()) return false
    return win.isMinimized() || !win.isVisible() || !win.isFocused()
  }

  private flush(): void {
    const batch = this.pending
    this.pending = []
    this.timer = null
    const last = batch.at(-1)
    // The user may have come back, or switched it off, while the batch gathered.
    if (last === undefined || !this.wanted()) return
    const { sink } = this.options
    if (!sink.isSupported()) return
    const failed = batch.filter((item) => item.outcome === 'failure').length
    const text =
      batch.length === 1 ? workNotificationText(last.kind, last.outcome) : collapsedNotificationText(batch.length, failed)
    const target: NotificationOpen = {
      route: WORK_KIND_ROUTES[last.kind],
      ...(last.conversationId === undefined ? {} : { conversationId: last.conversationId })
    }
    sink.show(
      {
        kind: batch.length === 1 ? last.kind : 'several',
        outcome: failed > 0 ? 'failure' : 'success',
        ...text,
        silent: !this.options.settings().notify_sound
      },
      () => {
        if (!this.focusWindow()) return
        const parsed = notificationOpenSchema.safeParse(target)
        if (parsed.success) this.options.open(parsed.data)
      }
    )
  }

  /** Brings the main window back. False when there is none. */
  private focusWindow(): boolean {
    const win = this.options.window()
    if (win === null || win.isDestroyed()) return false
    if (win.isMinimized()) win.restore()
    win.show()
    win.focus()
    return true
  }
}

/**
 * The AppUserModelID notifications are shown under: electron-builder.yml's `appId`, which the
 * NSIS installer stamps on the Start-menu and desktop shortcuts. Windows shows a desktop app's
 * toast only for an ID a Start-menu shortcut carries, and Electron's own fallback
 * (`electron.app.<name>`) is carried by none.
 */
export const APP_USER_MODEL_ID = 'io.github.rorsaeed.aipromptwriter'

/** Gives the process that ID on Windows; elsewhere there is nothing to set. */
export function setWindowsAppUserModelId(
  target: { setAppUserModelId(id: string): void },
  platform: NodeJS.Platform = process.platform
): void {
  if (platform === 'win32') target.setAppUserModelId(APP_USER_MODEL_ID)
}

/** The real thing: Electron's `Notification`. */
export function electronNotificationSink(): NotificationSink {
  // Held so a notification is not collected before its click arrives.
  const live = new Set<Notification>()
  return {
    isSupported: () => Notification.isSupported(),
    show(request, onClick) {
      const notification = new Notification({ title: request.title, body: request.body, silent: request.silent })
      live.add(notification)
      const forget = (): void => {
        live.delete(notification)
      }
      notification.on('click', () => {
        forget()
        onClick()
      })
      notification.on('close', forget)
      notification.on('failed', forget)
      notification.show()
    }
  }
}

/** A sink that shows nothing and keeps every request, the seam a test reads. */
export interface RecordingNotificationSink extends NotificationSink {
  readonly requests: readonly NotificationRequest[]
  /** Clicks the request at `index`, as a user would. */
  click(index: number): void
}

/**
 * Records each request in memory and, given a file, appends it there as one JSON line, so an
 * e2e test can read what would have been shown.
 */
export function recordingNotificationSink(file?: string): RecordingNotificationSink {
  const requests: NotificationRequest[] = []
  const clicks: Array<() => void> = []
  return {
    requests,
    isSupported: () => true,
    show(request, onClick) {
      requests.push(request)
      clicks.push(onClick)
      if (file === undefined) return
      try {
        appendFileSync(file, `${JSON.stringify(request)}\n`, 'utf8')
      } catch {
        // A test's record only; the app goes on without it.
      }
    },
    click(index) {
      clicks[index]?.()
    }
  }
}

/** The file the recording sink writes under an overridden data root. */
export const NOTIFICATION_RECORD_FILE = 'notification-requests.jsonl'

/**
 * The sink for this launch: recording under `APA_APP_DATA_ROOT` (into that root's
 * `notification-requests.jsonl`), Electron's otherwise.
 */
export function createNotificationSink(env: NodeJS.ProcessEnv = process.env): NotificationSink {
  const root = env['APA_APP_DATA_ROOT']
  if (typeof root === 'string' && root.trim().length > 0) {
    return recordingNotificationSink(join(root, NOTIFICATION_RECORD_FILE))
  }
  return electronNotificationSink()
}

