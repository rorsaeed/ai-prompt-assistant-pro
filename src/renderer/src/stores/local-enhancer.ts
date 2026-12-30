import { create } from 'zustand'
import type {
  LocalEnhancerInstallState,
  LocalEnhancerStatusPayload
} from '@shared/ipc'
import { sevenLocalEnhancerModels, type LocalEnhancerCatalogModel } from '@shared/local-enhancer-models'

/**
 * Renderer mirror of `LocalEnhancerRuntime`,
 * which is a `ChangeNotifier` there and a `localEnhancer:changed` push here.
 *
 * The store holds **no path and no URL**. `serverBaseUrl` arrives only so the
 * config screen can say whether a server is up; every request that would use it
 * is issued in MAIN. The runtime's whole renderer-facing vocabulary is a
 * catalogue model id.
 *
 * `catalog` is MAIN's catalogue in use (`localEnhancer:catalog`), the models every renderer reader
 * looks a model id up in. Until it has arrived (`catalogLoaded` false) it holds the seven, so a picker renders before
 * the first round trip; a reader that would turn an id it does not know into the default waits for it first
 * (`ensureCatalog`), so a model the catalogue added is never mistaken for an unknown one.
 */

const IDLE: LocalEnhancerStatusPayload = {
  state: 'idle',
  statusText: 'No model loaded.',
  loadedModelId: null,
  serverBaseUrl: null,
  llamaBuild: '',
  storageRoot: '',
  progress: null
}

interface LocalEnhancerState {
  status: LocalEnhancerStatusPayload
  catalog: readonly LocalEnhancerCatalogModel[]
  /** Whether `catalog` is MAIN's answer yet, rather than the seven it starts with. */
  catalogLoaded: boolean
  installState: LocalEnhancerInstallState | null
  /** Progress lines as they arrive, for the two dialogs' log panes. */
  log: string[]
  refresh: () => Promise<void>
  /** MAIN's catalogue in use: asked for once, then the copy held (also when `refresh` already read it). */
  ensureCatalog: () => Promise<readonly LocalEnhancerCatalogModel[]>
  /**
   * Reads MAIN's catalogue in use again, whatever is held: after the model list read a newer copy, or a
   * status arrived with another `catalogRevision`. Never a rejection.
   */
  reloadCatalog: () => Promise<readonly LocalEnhancerCatalogModel[]>
  refreshInstallState: () => Promise<LocalEnhancerInstallState>
  /** Subscribes to `localEnhancer:changed`; returns the unsubscribe. */
  subscribe: () => () => void
  clearLog: () => void
  installRuntime: () => Promise<LocalEnhancerStatusPayload>
  load: (modelId: string) => Promise<LocalEnhancerStatusPayload>
  unload: () => Promise<void>
  cancel: () => Promise<void>
  applySettings: () => Promise<void>
  /** MAIN's folder dialog; resolves true when a folder was picked and applied. */
  chooseStorageFolder: () => Promise<boolean>
  /** Opens the resolved root in Explorer; resolves false when it would not open. */
  openStorageFolder: () => Promise<boolean>
}

/** The one catalogue read in flight, shared by every reader that asks while it runs. */
let catalogRead: Promise<readonly LocalEnhancerCatalogModel[]> | null = null

export const useLocalEnhancerStore = create<LocalEnhancerState>((set, get) => ({
  status: IDLE,
  // The seven, so a picker renders before the first IPC round trip lands; `refresh` replaces them with MAIN's
  // catalogue in use, which holds the same seven and the models it added.
  catalog: sevenLocalEnhancerModels(),
  catalogLoaded: false,
  installState: null,
  log: [],

  refresh: async () => {
    const [status, catalog] = await Promise.all([
      window.api.localEnhancer.status(),
      window.api.localEnhancer.catalog()
    ])
    set({ status, catalog, catalogLoaded: true })
  },

  reloadCatalog: async () => {
    try {
      const catalog = await window.api.localEnhancer.catalog()
      set({ catalog, catalogLoaded: true })
      return catalog
    } catch {
      return get().catalog
    }
  },

  ensureCatalog: async () => {
    if (get().catalogLoaded) return get().catalog
    catalogRead ??= window.api.localEnhancer
      .catalog()
      .then((catalog) => {
        set({ catalog, catalogLoaded: true })
        return catalog
      })
      // Never a rejection: a reader that cannot reach MAIN goes on with the copy held, as before the catalogue.
      .catch(() => get().catalog)
      .finally(() => {
        catalogRead = null
      })
    return catalogRead
  },

  refreshInstallState: async () => {
    const installState = await window.api.localEnhancer.installState()
    set({ installState })
    return installState
  },

  subscribe: () =>
    window.api.localEnhancer.onChanged((status) => {
      // A newer catalogue was read (by the model list): every picker reads it again.
      const before = get().status.catalogRevision
      if (status.catalogRevision !== undefined && status.catalogRevision !== before && get().catalogLoaded) {
        void get().reloadCatalog()
      }
      set((current) => ({
        status,
        // Only a genuinely new line is appended: the runtime re-emits the same
        // text with a changed percentage on every progress tick, and a log that
        // repeats "Downloading…" 400 times is unreadable.
        log:
          status.statusText.length > 0 && current.log.at(-1) !== status.statusText
            ? [...current.log, status.statusText]
            : current.log
      }))
    }),

  clearLog: () => set({ log: [] }),

  installRuntime: async () => {
    const status = await window.api.localEnhancer.installRuntime()
    set({ status })
    await get().refreshInstallState()
    return status
  },

  load: async (modelId) => {
    const status = await window.api.localEnhancer.load(modelId)
    set({ status })
    await get().refreshInstallState()
    return status
  },

  unload: async () => {
    set({ status: await window.api.localEnhancer.unload() })
  },

  cancel: async () => {
    await window.api.localEnhancer.cancel()
  },

  applySettings: async () => {
    set({ status: await window.api.localEnhancer.applySettings() })
    await get().refreshInstallState()
  },

  chooseStorageFolder: async () => {
    const result = await window.api.localEnhancer.chooseStorageFolder()
    set({ status: result.status })
    if (result.changed) await get().refreshInstallState()
    return result.changed
  },

  openStorageFolder: async () => (await window.api.localEnhancer.openStorageFolder()).opened
}))

/** The ids of the catalogue the store holds, for `localEnhancerModelId` / `localEnhancerSettings`. */
export function localEnhancerCatalogIds(catalog: readonly LocalEnhancerCatalogModel[]): string[] {
  return catalog.map((model) => model.id)
}
