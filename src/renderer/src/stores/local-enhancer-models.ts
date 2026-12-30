import { useCallback, useEffect, useMemo, useRef } from 'react'
import { create } from 'zustand'
import type { LocalEnhancerModelList, LocalEnhancerStatusPayload } from '@shared/ipc'
import { localEnhancerOwnFileModel, type LocalEnhancerCatalogModel } from '@shared/local-enhancer-models'
import { ipcMessage as message } from './ipc-message'
import { useLocalEnhancerStore } from './local-enhancer'

/**
 * Built-in AI · Text's model list: MAIN's view of every model of the catalogue in use (its state on
 * this computer, the queue, the drive's free space, how the published list was read), and the list's actions. The
 * renderer names a model by its id only; MAIN builds every address, checks every file and owns the queue.
 */

interface LocalEnhancerModelsState {
  view: LocalEnhancerModelList | null
  /** The view could not be read; null when it was. */
  loadError: string | null
  /** The app's sentence for the last refused action, by model id. */
  actionErrors: Readonly<Record<string, string>>
  /** Ids whose action (download, cancel, delete) was sent and not answered yet. */
  pending: readonly string[]
  /** Reads the view (no network). */
  load: () => Promise<void>
  download: (id: string) => Promise<void>
  cancel: (id: string) => Promise<void>
  remove: (id: string) => Promise<boolean>
  // The same three for a model chosen on Hugging Face, by its own channels.
  hubResume: (id: string) => Promise<void>
  hubCancel: (id: string) => Promise<void>
  hubRemove: (id: string) => Promise<boolean>
  /**
   * A model list opened; answers what to call when it closes. The first one open starts with no message an earlier
   * opening left (a refused action, a check's or a folder action's outcome): the store outlives the list. A second
   * list opened beside it takes nothing away from the one on screen, and the view and what is under way are not touched.
   */
  listOpened: () => () => void
  /** Subscribes to `localEnhancer:modelsChanged`; returns the unsubscribe. */
  subscribe: () => () => void
  // The user's own files. MAIN walks the folders; the list sends a folder id or a switch, never a path.
  /** A folder action (refresh, add, remove, the switch) is under way. */
  ownBusy: boolean
  /** The app's sentence for the last refused folder action; null when none. */
  ownError: string | null
  /** The last folder action's outcome in one line, for a screen reader and the list; null before any. */
  ownLine: string | null
  /** Walks every folder again (a header read again only for a file that changed); `quiet` says nothing and blocks nothing. */
  refreshOwn: (quiet?: boolean) => Promise<void>
  /** MAIN's folder dialog, then the folder joins the list. */
  addFolder: () => Promise<void>
  /** A folder the user added leaves the list (nothing in it is touched). */
  removeFolder: (folderId: string) => Promise<void>
  openFolder: (folderId: string) => Promise<void>
  setLmStudio: (on: boolean) => Promise<void>
}

export const useLocalEnhancerModelsStore = create<LocalEnhancerModelsState>((set, get) => {
  let openLists = 0
  const act = async (id: string, run: () => Promise<LocalEnhancerModelList>): Promise<boolean> => {
    set((state) => ({ pending: [...state.pending, id], actionErrors: withoutKey(state.actionErrors, id) }))
    try {
      set({ view: await run() })
      void useLocalEnhancerStore.getState().refreshInstallState().catch(() => undefined)
      return true
    } catch (cause) {
      set((state) => ({ actionErrors: { ...state.actionErrors, [id]: message(cause) } }))
      return false
    } finally {
      set((state) => ({ pending: state.pending.filter((pending) => pending !== id) }))
    }
  }

  return {
    view: null,
    loadError: null,
    actionErrors: {},
    pending: [],

    load: async () => {
      try {
        set({ view: await window.api.localEnhancer.modelList(), loadError: null })
      } catch (cause) {
        set({ loadError: message(cause) })
      }
    },

    download: async (id) => {
      await act(id, () => window.api.localEnhancer.downloadModel(id))
    },

    cancel: async (id) => {
      await act(id, () => window.api.localEnhancer.cancelModelDownload(id))
    },

    remove: (id) => act(id, () => window.api.localEnhancer.deleteModel(id)),

    hubResume: async (id) => {
      await act(id, () => window.api.localEnhancer.hubResume(id))
    },

    hubCancel: async (id) => {
      await act(id, () => window.api.localEnhancer.hubCancel(id))
    },

    hubRemove: (id) => act(id, () => window.api.localEnhancer.hubDelete(id)),

    listOpened: () => {
      if (openLists === 0) set({ actionErrors: {}, ownError: null, ownLine: null })
      openLists += 1
      return () => {
        openLists -= 1
      }
    },

    ownBusy: false,
    ownError: null,
    ownLine: null,

    refreshOwn: async (quiet = false) => {
      if (quiet) {
        try {
          set({ view: await window.api.localEnhancer.refreshOwnFiles() })
        } catch {
          // The list as MAIN last read it stays; Refresh says why, if it fails again.
        }
        return
      }
      await ownAction(set, async () => {
        const view = await window.api.localEnhancer.refreshOwnFiles()
        set({ view, loadError: null })
        return 'The folders were read again.'
      })
    },

    addFolder: async () => {
      await ownAction(set, async () => {
        const result = await window.api.localEnhancer.addOwnFolder()
        set({ view: result.view, loadError: null })
        return result.added ? 'The folder was added, and read.' : null
      })
    },

    removeFolder: async (folderId) => {
      await ownAction(set, async () => {
        const view = await window.api.localEnhancer.removeOwnFolder(folderId)
        set({ view, loadError: null })
        return 'The folder was removed from the list. Nothing in it was touched.'
      })
    },

    openFolder: async (folderId) => {
      set({ ownError: null })
      try {
        const { opened } = await window.api.localEnhancer.openOwnFolder(folderId)
        if (!opened) set({ ownError: 'That folder could not be opened.' })
      } catch (cause) {
        set({ ownError: message(cause) })
      }
    },

    setLmStudio: async (on) => {
      await ownAction(set, async () => {
        const view = await window.api.localEnhancer.setLmStudioFiles(on)
        set({ view, loadError: null })
        return on ? 'LM Studio’s models are read.' : 'LM Studio’s models are no longer read.'
      })
    },

    subscribe: () =>
      window.api.localEnhancer.onModelsChanged((view) => {
        const before = get().view
        set({ view })
        // A download that finished or a delete changes what the pickers say is here.
        const now = new Map([...view.entries, ...view.hub].map((entry) => [entry.id, entry.state]))
        const settledNow =
          before !== null &&
          [...before.entries, ...before.hub].some(
            (entry) => (entry.state === 'downloading' || entry.state === 'waiting') && now.get(entry.id) !== entry.state
          )
        if (settledNow) void useLocalEnhancerStore.getState().refreshInstallState().catch(() => undefined)
      })
  }
})

/** One folder action at a time: its busy flag, its error in the app's words, its outcome line. */
async function ownAction(
  set: (partial: Partial<LocalEnhancerModelsState>) => void,
  run: () => Promise<string | null>
): Promise<void> {
  set({ ownBusy: true, ownError: null })
  try {
    const line = await run()
    if (line !== null) set({ ownLine: line })
    void useLocalEnhancerStore.getState().refreshInstallState().catch(() => undefined)
  } catch (cause) {
    set({ ownError: message(cause) })
  } finally {
    set({ ownBusy: false })
  }
}

function withoutKey(record: Readonly<Record<string, string>>, key: string): Record<string, string> {
  const next = { ...record }
  delete next[key]
  return next
}

const ownModelsMemo = new WeakMap<LocalEnhancerModelList, readonly LocalEnhancerCatalogModel[]>()

/**
 * The user's own files as the pickers read a model (`localEnhancerOwnFileModel`: pictures only once the
 * server confirmed them, a thinking switch only by the measured rule), from the list's view; empty before it was read.
 * Memoized per view, so a selector returns the same array until MAIN pushes a new one.
 */
export function localEnhancerOwnModelsOf(view: LocalEnhancerModelList | null): readonly LocalEnhancerCatalogModel[] {
  if (view === null) return NO_OWN_MODELS
  const known = ownModelsMemo.get(view)
  if (known !== undefined) return known
  const read = view.own.files.map((file) => localEnhancerOwnFileModel(file))
  // MAIN pushes a new view several times a second while a model downloads. The same models stay the same array,
  // or every message that names its model would be drawn again at each push.
  const models = JSON.stringify(read) === JSON.stringify(lastOwnModels) ? lastOwnModels : read
  lastOwnModels = models
  ownModelsMemo.set(view, models)
  return models
}

const NO_OWN_MODELS: readonly LocalEnhancerCatalogModel[] = []
let lastOwnModels: readonly LocalEnhancerCatalogModel[] = NO_OWN_MODELS

/** The own files as models, read from the store (see `localEnhancerOwnModelsOf`). */
export function useLocalEnhancerOwnModels(): readonly LocalEnhancerCatalogModel[] {
  return useLocalEnhancerModelsStore((s) => localEnhancerOwnModelsOf(s.view))
}

/**
 * Reads the own files' list: MAIN's install state, then the list's view (no network). Never rejects.
 * Neither waits for the folders. The first time, MAIN starts the walk and answers with a view that says
 * so (`own.walkedAt` null); what the walk found comes only as a push, so a reader follows the pushes too.
 */
async function readLocalEnhancerOwnModels(): Promise<void> {
  await useLocalEnhancerStore.getState().refreshInstallState().catch(() => undefined)
  await useLocalEnhancerModelsStore.getState().load()
}

/** Reads the own files' list and follows MAIN's pushes, for a picker while it is open; returns the end of it. */
export function followLocalEnhancerOwnModels(): () => void {
  const unsubscribe = useLocalEnhancerModelsStore.getState().subscribe()
  void readLocalEnhancerOwnModels()
  return unsubscribe
}

/**
 * What the pickers know of the models on this computer, read and followed while `active` (the provider shown is
 * Built-in AI · Text): MAIN's view and its pushes, so a download or a delete changes a mark wherever it was started. A
 * load may have fetched the files first, and pushes no list of its own: its start and its end have the view read again,
 * and so does another llama.cpp build, which decides what a model needs.
 */
export function useLocalModelKnowledge(active: boolean): {
  readonly view: LocalEnhancerModelList | null
  readonly downloadedIds: readonly string[] | null
  readonly engineInstalled: boolean | null
  readonly status: Pick<LocalEnhancerStatusPayload, 'state' | 'loadedModelId'>
} {
  const view = useLocalEnhancerModelsStore((s) => s.view)
  const downloadedIds = useLocalEnhancerStore((s) => s.installState?.downloadedModelIds ?? null)
  const engineInstalled = useLocalEnhancerStore((s) => s.installState?.llamaCppInstalled ?? null)
  const llamaBuild = useLocalEnhancerStore((s) => s.status.llamaBuild)
  const state = useLocalEnhancerStore((s) => s.status.state)
  const loadedModelId = useLocalEnhancerStore((s) => s.status.loadedModelId)
  useEffect(() => (active ? followLocalEnhancerOwnModels() : undefined), [active])
  const now = `${state} ${loadedModelId ?? ''} ${llamaBuild}`
  const read = useRef(now)
  useEffect(() => {
    if (read.current === now) return
    read.current = now
    if (active) void useLocalEnhancerModelsStore.getState().load()
  }, [active, now])
  return useMemo(
    () => ({ view, downloadedIds, engineInstalled, status: { state, loadedModelId } }),
    [view, downloadedIds, engineInstalled, state, loadedModelId]
  )
}

/** The longest an export waits for the first walk of the user's folders, as MAIN's own lists do. */
const OWN_FILES_WAIT_MS = 5_000

/**
 * Reads the own files' list and waits for the first walk to end, but no longer than `OWN_FILES_WAIT_MS`
 * (a drive that does not answer can take minutes). Never rejects.
 */
export async function readLocalEnhancerOwnModelsWalked(): Promise<void> {
  const store = useLocalEnhancerModelsStore
  const walking = (): boolean => store.getState().view?.own.walkedAt === null
  const unsubscribe = store.getState().subscribe()
  try {
    await readLocalEnhancerOwnModels()
    if (!walking()) return
    await new Promise<void>((resolve) => {
      const done = (): void => {
        clearTimeout(timer)
        stop()
        resolve()
      }
      const timer = setTimeout(done, OWN_FILES_WAIT_MS)
      const stop = store.subscribe(() => {
        if (!walking()) done()
      })
    })
  } finally {
    unsubscribe()
  }
}

/** An own file's id anywhere in a text (a stored message's model, `own:<16 hex> (JSON)`). */
const OWN_ID_IN_TEXT = /own:[0-9a-f]{16}/gu

/**
 * `text` with every own file's id replaced by its display name (plain text), or by "a model file" while the
 * list does not name it. Any other text comes back as it was.
 */
export function localEnhancerOwnNamesIn(text: string, models: readonly LocalEnhancerCatalogModel[]): string {
  if (!text.includes('own:')) return text
  return text.replace(OWN_ID_IN_TEXT, (id) => models.find((model) => model.id === id)?.label ?? 'a model file')
}

let ownFollowed = false

/**
 * Reads the own files' list once, and follows MAIN's pushes from then on, the first time an own id is shown outside the
 * model list. Never before: reading the list may walk the user's folders, which happens only once one of them is in use.
 */
function followOwnFiles(): void {
  if (ownFollowed) return
  ownFollowed = true
  queueMicrotask(() => {
    const store = useLocalEnhancerModelsStore.getState()
    store.subscribe()
    if (store.view === null) void store.load()
  })
}

const catalogIds = new WeakMap<readonly LocalEnhancerCatalogModel[], RegExp | null>()

/** The catalogue's ids as whole words in a text: never a part of a longer id, a path, an address or a file's name. */
function catalogIdsIn(catalog: readonly LocalEnhancerCatalogModel[]): RegExp | null {
  const known = catalogIds.get(catalog)
  if (known !== undefined) return known
  const ids = catalog.map((model) => model.id).filter((id) => /^[a-z0-9_]+$/u.test(id))
  const pattern = ids.length === 0 ? null : new RegExp(`(?<![\\w./:\\\\-])(?:${ids.join('|')})(?![\\w-]|[./:\\\\]\\w)`, 'gu')
  catalogIds.set(catalog, pattern)
  return pattern
}

/** `text` with every id of the catalogue's models replaced by the model's name, as its lists name it. */
export function localEnhancerCatalogNamesIn(text: string, catalog: readonly LocalEnhancerCatalogModel[]): string {
  const pattern = catalogIdsIn(catalog)
  return pattern === null ? text : text.replace(pattern, (id) => catalog.find((model) => model.id === id)?.label ?? id)
}

/** `localEnhancerOwnNamesIn` over the store's list, where a text is otherwise shown as it was given. */
export function useLocalEnhancerOwnFileNames(): (text: string) => string {
  const models = useLocalEnhancerOwnModels()
  return useCallback(
    (text: string) => {
      if (!text.includes('own:')) return text
      followOwnFiles()
      return localEnhancerOwnNamesIn(text, models)
    },
    [models]
  )
}

/**
 * The names in the place of the ids, for any place that shows a model id: an own file's, and
 * a catalogue model's too. What is stored and sent keeps the id.
 */
export function useLocalEnhancerOwnNames(): (text: string) => string {
  const ownNames = useLocalEnhancerOwnFileNames()
  const catalog = useLocalEnhancerStore((s) => s.catalog)
  return useCallback((text: string) => ownNames(localEnhancerCatalogNamesIn(text, catalog)), [ownNames, catalog])
}
