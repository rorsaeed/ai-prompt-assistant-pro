import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { APP_TAB_ROUTES } from '@shared/app-tabs'
import { configSchema } from '@shared/config'
import { configPatchSchema } from '@shared/ipc/config'
import { notificationOpenSchema, workDoneReportSchema } from '@shared/ipc'
import {
  NOTIFY_COLLAPSE_WINDOW_MS,
  WORK_KINDS,
  WORK_OUTCOMES,
  workNotificationText,
  type WorkKind,
  type WorkOutcome
} from '@shared/work-notifications'

/**
 * the notifier MAIN tells when long work finishes. It shows one Windows notification
 * per completion (several close together collapse into one) only while `notify_when_done` is on
 * and the window is in the background; its words are the app's own; under `APA_APP_DATA_ROOT` the
 * real `Notification` is never constructed.
 */

const electron = vi.hoisted(() => {
  const instances: Array<{ options: unknown; handlers: Map<string, () => void>; shown: boolean }> = []
  const supported = { value: true }
  const NotificationMock = vi.fn(function (this: unknown, options: unknown) {
    const instance = { options, handlers: new Map<string, () => void>(), shown: false }
    instances.push(instance)
    return {
      on: (event: string, handler: () => void) => {
        instance.handlers.set(event, handler)
      },
      show: () => {
        instance.shown = true
      }
    }
  })
  Object.assign(NotificationMock, { isSupported: () => supported.value })
  return { NotificationMock, instances, supported }
})

vi.mock('electron', () => ({ Notification: electron.NotificationMock }))

const {
  WorkNotifier,
  createNotificationSink,
  recordingNotificationSink,
  NOTIFICATION_RECORD_FILE,
  APP_USER_MODEL_ID,
  setWindowsAppUserModelId
} = await import('../../src/main/work-notifier')
type NotifierWindow = import('../../src/main/work-notifier').NotifierWindow

interface FakeWindow extends NotifierWindow {
  focused: boolean
  minimized: boolean
  visible: boolean
  destroyed: boolean
  calls: string[]
}

function fakeWindow(state: Partial<Pick<FakeWindow, 'focused' | 'minimized' | 'visible' | 'destroyed'>> = {}): FakeWindow {
  const win: FakeWindow = {
    focused: false,
    minimized: false,
    visible: true,
    destroyed: false,
    calls: [],
    ...state,
    isDestroyed: () => win.destroyed,
    isFocused: () => win.focused,
    isMinimized: () => win.minimized,
    isVisible: () => win.visible,
    restore: () => {
      win.calls.push('restore')
      win.minimized = false
    },
    show: () => {
      win.calls.push('show')
    },
    focus: () => {
      win.calls.push('focus')
      win.focused = true
    }
  }
  return win
}

function bench(
  options: { enabled?: boolean; sound?: boolean; win?: FakeWindow | null; supported?: boolean } = {}
): {
  notifier: InstanceType<typeof WorkNotifier>
  sink: ReturnType<typeof recordingNotificationSink>
  settings: { notify_when_done: boolean; notify_sound: boolean }
  win: FakeWindow | null
  opened: unknown[]
} {
  const settings = { notify_when_done: options.enabled ?? true, notify_sound: options.sound ?? false }
  const win = options.win === undefined ? fakeWindow() : options.win
  const recording = recordingNotificationSink()
  const sink = options.supported === false ? { ...recording, isSupported: () => false } : recording
  const opened: unknown[] = []
  const notifier = new WorkNotifier({
    settings: () => settings,
    window: () => win,
    sink,
    open: (target) => opened.push(target)
  })
  return { notifier, sink: recording, settings, win, opened }
}

beforeEach(() => {
  vi.useFakeTimers()
  electron.instances.length = 0
  electron.NotificationMock.mockClear()
  electron.supported.value = true
})

afterEach(() => {
  vi.useRealTimers()
})

describe('when a notification is shown', () => {
  it('sends nothing while the setting is off', () => {
    const { notifier, sink } = bench({ enabled: false })
    notifier.workDone({ kind: 'bulk-analysis', outcome: 'success' })
    vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS * 2)
    expect(sink.requests).toEqual([])
  })

  it('sends nothing while the window is focused', () => {
    const { notifier, sink } = bench({ win: fakeWindow({ focused: true }) })
    notifier.workDone({ kind: 'bulk-analysis', outcome: 'success' })
    vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS * 2)
    expect(sink.requests).toEqual([])
  })

  it('counts a minimised or hidden window as the background, even when it reports focus', () => {
    for (const win of [fakeWindow({ focused: true, minimized: true }), fakeWindow({ focused: true, visible: false })]) {
      const { notifier, sink } = bench({ win })
      notifier.workDone({ kind: 'bulk-analysis', outcome: 'success' })
      vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
      expect(sink.requests).toHaveLength(1)
    }
  })

  it('sends nothing with no window, or a destroyed one', () => {
    for (const win of [null, fakeWindow({ destroyed: true })]) {
      const { notifier, sink } = bench({ win })
      notifier.workDone({ kind: 'bulk-analysis', outcome: 'success' })
      vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
      expect(sink.requests).toEqual([])
    }
  })

  it('sends one notification per completion while the window is unfocused', () => {
    const { notifier, sink } = bench()
    notifier.workDone({ kind: 'bulk-analysis', outcome: 'success' })
    vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
    expect(sink.requests).toEqual([
      { kind: 'bulk-analysis', outcome: 'success', title: 'Bulk Analysis finished', body: 'Bulk Analysis · Click to open', silent: true }
    ])
    notifier.workDone({ kind: 'bulk-analysis', outcome: 'failure' })
    vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
    expect(sink.requests).toHaveLength(2)
    expect(sink.requests[1]).toMatchObject({ kind: 'bulk-analysis', outcome: 'failure' })
  })

  it('does not show a gathered notification once the user is back, or the setting is off', () => {
    const back = bench()
    back.notifier.workDone({ kind: 'bulk-analysis', outcome: 'success' })
    if (back.win !== null) back.win.focused = true
    vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
    expect(back.sink.requests).toEqual([])

    const off = bench()
    off.notifier.workDone({ kind: 'bulk-analysis', outcome: 'success' })
    off.settings.notify_when_done = false
    vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
    expect(off.sink.requests).toEqual([])
  })

  it('shows nothing, and breaks nothing, where the system has no notifications', () => {
    const { notifier, sink } = bench({ supported: false })
    expect(() => {
      notifier.workDone({ kind: 'bulk-analysis', outcome: 'success' })
      vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
    }).not.toThrow()
    expect(sink.requests).toEqual([])
    expect(notifier.test()).toEqual({ shown: false })
  })

  it('drops what is gathering when disposed', () => {
    const { notifier, sink } = bench()
    notifier.workDone({ kind: 'bulk-analysis', outcome: 'success' })
    notifier.dispose()
    vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS * 2)
    expect(sink.requests).toEqual([])
  })
})

describe('what a notification says', () => {
  it('gives success and failure different titles, for every kind', () => {
    for (const kind of WORK_KINDS) {
      const success = workNotificationText(kind, 'success')
      const failure = workNotificationText(kind, 'failure')
      expect(success.title).not.toBe(failure.title)
      expect(success.title.length).toBeGreaterThan(0)
      expect(failure.title.length).toBeGreaterThan(0)
    }
    const titles = WORK_KINDS.flatMap((kind) => WORK_OUTCOMES.map((outcome) => workNotificationText(kind, outcome).title))
    expect(new Set(titles).size).toBe(titles.length)
  })

  it('collapses several completions within the window into one', () => {
    const { notifier, sink } = bench()
    notifier.workDone({ kind: 'bulk-analysis', outcome: 'success' })
    vi.advanceTimersByTime(500)
    notifier.workDone({ kind: 'bulk-analysis', outcome: 'failure' })
    vi.advanceTimersByTime(500)
    notifier.workDone({ kind: 'bulk-analysis', outcome: 'success', conversationId: 'conv-1' })
    vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
    expect(sink.requests).toEqual([
      {
        kind: 'several',
        outcome: 'failure',
        title: '3 tasks finished',
        body: '1 failed · Click to open the latest',
        silent: true
      }
    ])
    // A click opens the latest one's place.
    sink.click(0)
    expect(sink.requests).toHaveLength(1)
  })

  it('follows notify_sound for silent', () => {
    const quiet = bench({ sound: false })
    quiet.notifier.workDone({ kind: 'bulk-analysis', outcome: 'success' })
    vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
    expect(quiet.sink.requests[0]?.silent).toBe(true)

    const loud = bench({ sound: true })
    loud.notifier.workDone({ kind: 'bulk-analysis', outcome: 'success' })
    vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
    expect(loud.sink.requests[0]?.silent).toBe(false)
    expect(loud.notifier.test()).toEqual({ shown: true })
    expect(loud.sink.requests[1]).toMatchObject({ kind: 'test', silent: false })
  })

  it('never carries the caller’s prompt, a path or a model reply, on any completion path', async () => {
    const SENTINELS = [
      'PROMPT-SENTINEL-a red fox at dawn',
      'C:\\Users\\someone\\Documents\\SENTINEL-secret.png',
      '/home/someone/SENTINEL-clip.mp4',
      'MODEL-REPLY-SENTINEL the answer is 42',
      'conv-SENTINEL-id'
    ]
    const { notifier, sink } = bench({ sound: true })
    // Every kind and outcome, alone and collapsed, with sentinel text everywhere a caller could put it.
    for (const kind of WORK_KINDS) {
      for (const outcome of WORK_OUTCOMES) {
        notifier.workDone({ kind, outcome, conversationId: 'conv-SENTINEL-id' })
        vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
        // A caller that smuggles extra fields in is ignored.
        notifier.workDone({ kind, outcome, prompt: SENTINELS[0], path: SENTINELS[1] } as unknown as {
          kind: WorkKind
          outcome: WorkOutcome
        })
        notifier.workDone({ kind, outcome, reply: SENTINELS[3] } as unknown as { kind: WorkKind; outcome: WorkOutcome })
        vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
      }
    }
    vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
    notifier.test()

    expect(sink.requests.length).toBeGreaterThan(WORK_KINDS.length * 2)
    const shown = JSON.stringify(sink.requests)
    for (const sentinel of SENTINELS) expect(shown).not.toContain(sentinel)
    expect(shown).not.toContain('SENTINEL')
    expect(shown).not.toMatch(/[A-Za-z]:\\|\/home\//)
  })
})

describe('a click', () => {
  it('restores and focuses the window and opens the work’s tab and conversation', () => {
    const win = fakeWindow({ minimized: true })
    const { notifier, sink, opened } = bench({ win })
    notifier.workDone({ kind: 'bulk-analysis', outcome: 'success', conversationId: 'conv-7' })
    vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
    sink.click(0)
    expect(win.calls).toEqual(['restore', 'show', 'focus'])
    expect(opened).toEqual([{ route: '/bulk-analysis', conversationId: 'conv-7' }])
  })

  it('opens each kind’s own tab, always one of the nine', () => {
    const routes: Record<WorkKind, string> = {
      'bulk-analysis': '/bulk-analysis'
    }
    for (const kind of WORK_KINDS) {
      const { notifier, sink, opened } = bench()
      notifier.workDone({ kind, outcome: 'success' })
      vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
      sink.click(0)
      expect(opened).toEqual([{ route: routes[kind] }])
      expect(APP_TAB_ROUTES).toContain(routes[kind])
    }
  })

  it('on the test notification only brings the window back', () => {
    const win = fakeWindow()
    const { notifier, sink, opened } = bench({ win })
    notifier.test()
    sink.click(0)
    expect(win.calls).toEqual(['show', 'focus'])
    expect(opened).toEqual([])
  })
})

describe('the sink', () => {
  let root = ''
  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'apa-notify-'))
  })
  afterEach(() => {
    rmSync(root, { recursive: true, force: true })
  })

  it('under APA_APP_DATA_ROOT records instead of constructing a real Notification', () => {
    const sink = createNotificationSink({ APA_APP_DATA_ROOT: root })
    const notifier = new WorkNotifier({
      settings: () => ({ notify_when_done: true, notify_sound: false }),
      window: () => fakeWindow(),
      sink,
      open: () => undefined
    })
    notifier.workDone({ kind: 'bulk-analysis', outcome: 'failure' })
    vi.advanceTimersByTime(NOTIFY_COLLAPSE_WINDOW_MS)
    notifier.test()
    expect(electron.NotificationMock).not.toHaveBeenCalled()
    const lines = readFileSync(join(root, NOTIFICATION_RECORD_FILE), 'utf8').trim().split('\n')
    expect(lines.map((line) => JSON.parse(line) as unknown)).toEqual([
      {
        kind: 'bulk-analysis',
        outcome: 'failure',
        title: 'Bulk Analysis failed',
        body: 'Bulk Analysis · Click to open',
        silent: true
      },
      {
        kind: 'test',
        outcome: 'success',
        title: 'Notifications are working',
        body: 'You will see one like this when long work finishes',
        silent: true
      }
    ])
  })

  it('without the override shows a real Notification with the words and the silent flag', () => {
    const sink = createNotificationSink({})
    const clicked = vi.fn()
    sink.show({ kind: 'bulk-analysis', outcome: 'success', title: 'Bulk Analysis finished', body: 'Bulk Analysis · Click to open', silent: false }, clicked)
    expect(electron.NotificationMock).toHaveBeenCalledTimes(1)
    expect(electron.instances[0]?.options).toEqual({ title: 'Bulk Analysis finished', body: 'Bulk Analysis · Click to open', silent: false })
    expect(electron.instances[0]?.shown).toBe(true)
    electron.instances[0]?.handlers.get('click')?.()
    expect(clicked).toHaveBeenCalledTimes(1)
  })

  it('reports Notification.isSupported', () => {
    electron.supported.value = false
    expect(createNotificationSink({}).isSupported()).toBe(false)
    electron.supported.value = true
    expect(createNotificationSink({}).isSupported()).toBe(true)
  })
})

describe('the IPC shapes', () => {
  it('refuses a click target outside the nine tab routes', () => {
    for (const route of APP_TAB_ROUTES) expect(notificationOpenSchema.safeParse({ route }).success).toBe(true)
    for (const route of ['/settings', '/settings/storage', 'https://example.com', 'file:///C:/x', '', '/chat/../x']) {
      expect(notificationOpenSchema.safeParse({ route }).success).toBe(false)
    }
    expect(notificationOpenSchema.safeParse({ route: '/chat', conversationId: 'c1' }).success).toBe(true)
    expect(notificationOpenSchema.safeParse({ route: '/chat', conversationId: '' }).success).toBe(false)
    expect(notificationOpenSchema.safeParse({ route: '/chat', extra: 'x' }).success).toBe(false)
  })

  it('takes only a renderer-run kind and an outcome from the renderer, never text', () => {
    expect(workDoneReportSchema.safeParse({ kind: 'bulk-analysis', outcome: 'success' }).success).toBe(true)
    expect(workDoneReportSchema.safeParse({ kind: 'anything-else', outcome: 'success' }).success).toBe(false)
    expect(workDoneReportSchema.safeParse({ kind: 'bulk-analysis', outcome: 'cancelled' }).success).toBe(false)
    expect(workDoneReportSchema.safeParse({ kind: 'bulk-analysis', outcome: 'success', title: 'x' }).success).toBe(false)
  })
})

describe('the two config keys', () => {
  it('default to off from an empty object and from a config written before this set', () => {
    expect(configSchema.parse({})).toMatchObject({ notify_when_done: false, notify_sound: false })
    const fixture = JSON.parse(
      readFileSync(join(__dirname, '..', 'fixtures', 'older-config', 'config.json'), 'utf8')
    ) as Record<string, unknown>
    expect(fixture).not.toHaveProperty('notify_when_done')
    expect(configSchema.parse(fixture)).toMatchObject({ notify_when_done: false, notify_sound: false })
  })

  it('read a bad value as false, never failing the parse', () => {
    for (const bad of ['true', 1, null, {}, []]) {
      const parsed = configSchema.parse({ notify_when_done: bad, notify_sound: bad })
      expect(parsed.notify_when_done).toBe(false)
      expect(parsed.notify_sound).toBe(false)
    }
    expect(configSchema.parse({ notify_when_done: true, notify_sound: true })).toMatchObject({
      notify_when_done: true,
      notify_sound: true
    })
  })

  it('travel the patch as booleans only', () => {
    expect(configPatchSchema.safeParse({ notify_when_done: true, notify_sound: false }).success).toBe(true)
    expect(configPatchSchema.safeParse({ notify_when_done: 'yes' }).success).toBe(false)
  })
})

/**
 * Audit A1: Windows shows a desktop app's toast only under the AppUserModelID its Start-menu
 * shortcut carries. The NSIS installer stamps the shortcuts with electron-builder.yml's `appId`;
 * without `app.setAppUserModelId` Electron uses `electron.app.<name>`, which no shortcut carries.
 */
describe('the Windows app identity notifications are shown under', () => {
  it('is the appId the installer stamps on the shortcuts', () => {
    const builder = readFileSync(join(__dirname, '..', '..', 'electron-builder.yml'), 'utf8')
    const appId = /^appId:\s*(\S+)\s*$/m.exec(builder)?.[1]
    expect(appId).toBeDefined()
    expect(APP_USER_MODEL_ID).toBe(appId)
  })

  it('is set on Windows only', () => {
    const set = vi.fn()
    setWindowsAppUserModelId({ setAppUserModelId: set }, 'win32')
    expect(set).toHaveBeenCalledExactlyOnceWith(APP_USER_MODEL_ID)
    const other = vi.fn()
    setWindowsAppUserModelId({ setAppUserModelId: other }, 'linux')
    expect(other).not.toHaveBeenCalled()
  })

  it('is set by MAIN before the app is ready, so before any window or notification', () => {
    const main = readFileSync(join(__dirname, '..', '..', 'src', 'main', 'index.ts'), 'utf8')
    const call = main.indexOf('setWindowsAppUserModelId(app)')
    expect(call).toBeGreaterThan(-1)
    expect(call).toBeLessThan(main.indexOf('.whenReady()'))
  })
})
