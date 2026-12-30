import { dirname, join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { BrowserWindow, app, dialog, nativeTheme, screen, session, shell } from 'electron'
import type { Database as Db } from 'better-sqlite3'

import { systemClock } from '@shared/clock'
import { IPC } from '@shared/ipc'
import { clampUiZoom } from '@shared/ui-zoom'
import {
  effectiveLlamaCppBuild,
  storedLlamaCppBackend,
  DEFAULT_LOCAL_ENHANCER_STORAGE_MODE,
  resolveLocalEnhancerStorageRoot
} from '@shared/local-enhancer'
import { windowIconOptions } from './app-icon'
import { backgroundWindowRequested, keepParked, parkedPosition } from './background-window'
import { ConfigStore } from './config-store'
import { attachContextMenu } from './context-menu'
import { openDatabase } from './database'

import { FileService } from './files'

import { cancelAllRuns, registerIpc, startupTasksEnabled } from './ipc'
import { installPermissionHandlers } from './permissions'

import { broadcastConfig } from './ipc/config'

import { appPaths, ensureDirectories } from './paths'
import {
  ChatRepository } from './repositories'
import { SystemPromptStore } from './system-prompts'
import { UniversalPromptStore } from './universal-prompts'
import { attachUiZoom } from './ui-zoom'
import { followSystemColorScheme, windowBackgroundFor } from './window-background'
import {
  DEFAULT_WINDOW_SIZE,
  MIN_WINDOW_SIZE,
  attachWindowBoundsTracker,
  resolveWindowPlacement
} from './window-state'
import type { WindowPlacement } from './window-state'

import { PromptLibraryMediaService } from './prompt-library-media'
import { PromptFavoritesStore } from './prompt-favorites'
import { FfmpegService } from './ffmpeg'
import { SvgExportService } from './svg-export'
import { TempAutoClean, createFolderOpener, deleteOldTempFiles } from './storage'
import { WorkNotifier, createNotificationSink, setWindowsAppUserModelId } from './work-notifier'

import { LocalEnhancerRuntime } from './local-enhancer'

import { LOCAL_ENHANCER_PROVIDER_ID } from '@shared/config'

let database: Db | null = null
let localEnhancer: LocalEnhancerRuntime | null = null
/** llama-server being stopped, until the quit has waited for it. */
let localEnhancerStopping: Promise<void> | null = null
/** The automatic temp clean-up's daily check. */
let tempAutoCleanSchedule: TempAutoClean | null = null
/** Notifications when long work finishes in the background. */
let workNotifier: WorkNotifier | null = null

/**
 * `backgroundColor` is the stored design's `--surface-app` for the stored mode
 * and theme, so the window never shows a foreign colour before
 * the renderer's first paint. The config broadcast keeps it current afterwards.
 *
 * `placement` is where it opens (`./window-state.ts`): centred and then
 * maximized; where the user left it; or parked off screen for an
 * end-to-end run.
 */
function createWindow(backgroundColor: string, uiZoom: number, placement: WindowPlacement): BrowserWindow {
  // End-to-end runs only (`APA_BACKGROUND_WINDOW`): off every display, never activated.
  const parked =
    placement.kind === 'parked'
      ? { ...parkedPosition(screen, placement.size.width), ...placement.size }
      : null
  const window = new BrowserWindow({
    // 800x600 minimum, centred, hidden Windows title bar.
    ...DEFAULT_WINDOW_SIZE,
    minWidth: MIN_WINDOW_SIZE.width,
    minHeight: MIN_WINDOW_SIZE.height,
    center: true,
    ...(placement.kind === 'restore' ? { ...placement.bounds, center: false } : {}),
    // A parked window has no resize border: on Electron 45 a frameless window off every
    // display that keeps one grows by the border's 16 x 8 px whenever a test resizes it.
    ...(parked === null ? {} : { ...parked, center: false, focusable: false, thickFrame: false }),
    show: false,
    title: 'AI Prompt Writer',
    // The app's one icon, in the taskbar and in an unpackaged run too.
    ...windowIconOptions(),
    frame: process.platform !== 'win32',
    backgroundColor,
    webPreferences: {
      preload: join(import.meta.dirname, '../preload/index.js'),
      // all three are gate-enforced.
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
      // The stored interface size from the first frame; `attachUiZoom`
      // keeps it current afterwards.
      zoomFactor: clampUiZoom(uiZoom) / 100
    }
  })

  window.on('ready-to-show', () => {
    if (placement.kind === 'parked') {
      window.showInactive()
      return
    }
    // The app maximizes once initialization completes. With the window's
    // place remembered it maximizes only when it was maximized when it closed.
    if (placement.maximize) window.maximize()
    window.show()
  })
  if (parked !== null) keepParked(window, screen)

  const notifyMaximized = (): void => {
    if (!window.isDestroyed()) {
      window.webContents.send(IPC.windowMaximizeChanged, window.isMaximized())
    }
  }
  window.on('maximize', notifyMaximized)
  window.on('unmaximize', notifyMaximized)
  window.on('enter-full-screen', notifyMaximized)
  window.on('leave-full-screen', notifyMaximized)

  // Any window.open or in-page navigation to an external origin goes to the
  // system browser, never to a new Electron window.
  window.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith('http:') || url.startsWith('https:')) void shell.openExternal(url)
    return { action: 'deny' }
  })

  // Cut, Copy, Paste and Select all on a right-click in a text field or a selection.
  attachContextMenu(window.webContents)

  // Defence in depth behind the renderer's drag guards: nothing may replace the
  // app document. The renderer only ever moves within its own hash routes, so
  // any navigation to a different document is a dropped file or a stray link.
  window.webContents.on('will-navigate', (event, url) => {
    const current = window.webContents.getURL()
    const sameDocument = url.split('#')[0] === current.split('#')[0]
    if (sameDocument) return
    event.preventDefault()
    if (url.startsWith('http:') || url.startsWith('https:')) void shell.openExternal(url)
  })

  if (process.env['ELECTRON_RENDERER_URL']) {
    void window.loadURL(process.env['ELECTRON_RENDERER_URL'])
  } else {
    void window.loadFile(join(import.meta.dirname, '../renderer/index.html'))
  }

  return window
}

/**
 * Bootstrap failures — an unopenable database, an unwritable app-data root —
 * used to reject into nothing: no window, no message, no exit code, just a
 * process sitting there. The rejection is handled here so a fatal startup
 * error is reported and the app exits instead of hanging.
 */
// Before any window or notification, so toasts carry the installed shortcuts' ID.
setWindowsAppUserModelId(app)

void app
  .whenReady()
  .then(async () => {
    // Every permission request of any page is refused, but the clipboard and full screen the page already uses.
    const devPage = process.env['ELECTRON_RENDERER_URL']
    installPermissionHandlers(
      session.defaultSession,
      devPage !== undefined && devPage.length > 0
        ? devPage
        : pathToFileURL(join(import.meta.dirname, '../renderer/index.html')).href
    )
    const paths = appPaths()
    ensureDirectories(paths)

    const config = new ConfigStore(paths)
    const promptFavorites = new PromptFavoritesStore(paths.promptFavoritesFile)
    const promptLibraryMedia = new PromptLibraryMediaService(() => config.get().default_save_folder)
    database = openDatabase(paths.databaseFile)
    const chats = new ChatRepository(database, systemClock)

    const prompts = new SystemPromptStore(paths)
    const universalPrompts = new UniversalPromptStore()
    const files = new FileService(paths, () => config.get().default_save_folder)
    const ffmpeg = new FfmpegService({
      supportDir: paths.appSupportDir,
      workDir: paths.mediaToolsDir
    })
    const svgExports = new SvgExportService({ ffmpeg, saveFolder: () => config.get().default_save_folder })
    const localEnhancerProvider = config.providerConfig(LOCAL_ENHANCER_PROVIDER_ID)
    // The runtime is constructed at startup and seeds it from
    // config. Nothing is downloaded or spawned until something asks for a
    // model, so this costs a couple of string reads. Its isolation policy
    // (`local-enhancer-isolation.ts`: a test's fake llama-server, `APA_APP_DATA_ROOT`) is read in its
    // constructor, before any side effect, and under a test data root its default storage root is inside it.
    localEnhancer = new LocalEnhancerRuntime({
      llamaBuild: effectiveLlamaCppBuild(localEnhancerProvider.llama_cpp_build),
      llamaBackend: storedLlamaCppBackend(localEnhancerProvider.llama_cpp_backend),
      storageRoot: resolveLocalEnhancerStorageRoot(
        localEnhancerProvider.local_enhancer_storage_mode ??
          DEFAULT_LOCAL_ENHANCER_STORAGE_MODE,
        localEnhancerProvider.local_enhancer_custom_path ?? '',
        dirname(app.getPath('exe'))
      ),
      workDir: paths.mediaToolsDir,
      onStatus: (status) => {
        for (const win of BrowserWindow.getAllWindows()) {
          if (!win.isDestroyed()) win.webContents.send(IPC.localEnhancerChanged, status)
        }
      }
    })

    // A llama-server a crashed run of the app left behind, with the folder that holds its key.
    void localEnhancer.endLeftovers()

    // One notification when long work finishes while the window is in the
    // background. `appWindow` is the app's own window; under
    // `APA_APP_DATA_ROOT` the sink records instead of showing.
    let appWindow: BrowserWindow | null = null
    const notifier = new WorkNotifier({
      settings: () => config.get(),
      window: () => appWindow,
      sink: createNotificationSink(),
      open: (target) => {
        if (appWindow !== null && !appWindow.isDestroyed()) {
          appWindow.webContents.send(IPC.appNotificationOpen, target)
        }
      }
    })
    workNotifier = notifier

    registerIpc({
      notifier,
      // Under `APA_APP_DATA_ROOT` an "Open" is recorded, never shown in Explorer.
      openFolder: createFolderOpener((path) => shell.openPath(path)),
      config,
      db: database,
      chats,
      prompts,
      universalPrompts,
      promptFavorites,
      promptLibraryMedia,
      files,
      ffmpeg,
      svgExports,
      localEnhancer,
      paths,
      appVersion: app.getVersion()
    })

    const windowBackground = (): string =>
      windowBackgroundFor(config.get(), nativeTheme.shouldUseDarkColors)
    const createThemedWindow = (): BrowserWindow => {
      const parkedRun = backgroundWindowRequested()
      const stored = config.get()
      const placement = resolveWindowPlacement({
        restore: stored.window_restore_bounds,
        saved: stored.window_bounds,
        workAreas: screen.getAllDisplays().map((display) => display.workArea),
        parked: parkedRun,
        primaryWorkArea: screen.getPrimaryDisplay().workArea
      })
      const window = createWindow(windowBackground(), stored.ui_zoom, placement)
      // While "Remember window size and place" is on, the window's normal bounds
      // and maximized state are saved as it moves and as it closes. A parked window's place is
      // off screen and is never saved.
      if (!parkedRun) {
        attachWindowBoundsTracker(window, {
          enabled: () => config.get().window_restore_bounds,
          save: (bounds) => {
            config.mutate((draft) => {
              draft.window_bounds = bounds
            })
          }
        })
      }
      // An OS light/dark switch under `theme_mode: system` moves
      // the window background with the page.
      followSystemColorScheme(window, () => config.get(), nativeTheme)
      // The window wears the stored interface size, and Ctrl + wheel or a
      // zoom chord stores a new one.
      attachUiZoom(window, {
        read: () => config.get().ui_zoom,
        write: (percent) => {
          broadcastConfig(
            config.mutate((draft) => {
              draft.ui_zoom = percent
            })
          )
        },
        screen
      })
      window.on('closed', () => {
        if (appWindow === window) appWindow = null
      })
      appWindow = window
      return window
    }
    const mainWindow = createThemedWindow()

    // Deletes temporary files older than `temp_auto_clean_days`, in exactly the
    // folders "Delete Temporary Files" empties. Stopped by `shutdown`.
    const tempAutoClean = new TempAutoClean({
      days: () => config.get().temp_auto_clean_days,
      clean: (days, now) => deleteOldTempFiles(paths, days, now)
    })
    tempAutoCleanSchedule = tempAutoClean

    mainWindow.webContents.once('did-finish-load', () => {
      // The automatic temp clean-up, once the window is showing and then at most
      // once a day. Off under `APA_DISABLE_STARTUP_TASKS`, and a no-op while the setting is Never.
      if (startupTasksEnabled()) tempAutoClean.start()
    })

    app.on('render-process-gone', (_event, _contents, details) => {
      console.error(`[main] the window's process ended (${details.reason}, exit code ${String(details.exitCode)})`)
    })

    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) createThemedWindow()
    })
  })
  .catch((cause: unknown) => {
    const detail = cause instanceof Error ? (cause.stack ?? cause.message) : String(cause)
    console.error('[main] fatal startup error', detail)
    dialog.showErrorBox('AI Prompt Writer failed to start', detail)
    app.exit(1)
  })

/**
 * cleanup happens in exactly one place, with each step in
 * its own swallow so a failure cannot block the close.
 *
 * llama-server is the one child process the app starts that outlives a single call (FFmpeg runs finish or fail on
 * their own): left running, it would strand a listening server and a loaded model after the window is gone.
 */
function shutdown(): void {
  try {
    cancelAllRuns()
  } catch {
    // per-step swallow
  }
  try {
    tempAutoCleanSchedule?.stop()
    tempAutoCleanSchedule = null
  } catch {
    // per-step swallow
  }
  try {
    workNotifier?.dispose()
    workNotifier = null
  } catch {
    // per-step swallow
  }
  try {
    // Kills `llama-server` **and its CUDA children** — `child.kill` alone
    // leaves them holding the GPU and the port after the window is gone.
    localEnhancerStopping = localEnhancer?.dispose() ?? null
    localEnhancer = null
  } catch {
    // per-step swallow
  }
  try {
    database?.close()
    database = null
  } catch {
    // per-step swallow
  }
}

app.on('before-quit', () => {
  shutdown()
})

/** How long the quit waits for llama-server to be gone. */
const SERVER_STOP_WAIT_MS = 5_000

let quitWaits = false

/** The tree kill is a helper process: an exit that did not wait for it would leave llama-server listening. */
app.on('will-quit', (event) => {
  if (localEnhancerStopping === null) return
  event.preventDefault()
  if (quitWaits) return
  quitWaits = true
  const timeout = new Promise<void>((resolve) => setTimeout(resolve, SERVER_STOP_WAIT_MS))
  void Promise.race([localEnhancerStopping.catch(() => undefined), timeout]).then(() => {
    // From a task of its own: with nothing to stop this is still inside the prevented quit, and
    // Electron ignores a quit asked for during one.
    setImmediate(() => {
      localEnhancerStopping = null
      app.quit()
    })
  })
})

app.on('window-all-closed', () => {
  shutdown()
  if (process.platform !== 'darwin') app.quit()
})
