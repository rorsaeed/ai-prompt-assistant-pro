import { create } from 'zustand'

/** The Prompts tab's favourites, kept in MAIN's file. The prompts themselves are bundled with the app. */
export interface PromptLibraryState {
  favoritePromptIds: ReadonlySet<string>
  isInitialized: boolean
  isInitializing: boolean
  initializationError: string | null

  initialize: () => Promise<void>
  togglePromptFavorite: (favoriteId: string) => Promise<void>
}

let writeQueue: Promise<void> = Promise.resolve()

export const usePromptLibraryStore = create<PromptLibraryState>((set, get) => ({
  favoritePromptIds: new Set<string>(),
  isInitialized: false,
  isInitializing: false,
  initializationError: null,

  initialize: async () => {
    if (get().isInitialized || get().isInitializing) return
    set({ isInitializing: true, initializationError: null })
    try {
      const ids = await window.api.promptLibrary.loadFavorites()
      set({ favoritePromptIds: new Set(ids), isInitialized: true, isInitializing: false })
    } catch (cause) {
      set({
        initializationError: cause instanceof Error ? cause.message : String(cause),
        isInitializing: false
      })
    }
  },

  /** Shown at once; the writes go out one after another, so the last one is what the file holds. */
  togglePromptFavorite: async (favoriteId) => {
    if (favoriteId.trim().length === 0) return
    const updated = new Set(get().favoritePromptIds)
    if (!updated.delete(favoriteId)) updated.add(favoriteId)
    set({ favoritePromptIds: updated })
    writeQueue = writeQueue
      .catch(() => undefined)
      .then(() => window.api.promptLibrary.saveFavorites([...updated]))
    await writeQueue
  }
}))
