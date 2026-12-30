import { create } from 'zustand'
import type { HubSort } from '@shared/hugging-face-models'
import type { LocalEnhancerHubListing, LocalEnhancerHubRepository } from '@shared/ipc'
import { useLocalEnhancerModelsStore } from './local-enhancer-models'
import { ipcMessage } from './ipc-message'

/**
 * The model list's search of Hugging Face: the words, one search's results page after page, the repository
 * that is open, and the check of a choice before its download. MAIN alone asks Hugging Face, and only when the user
 * searches, opens a result or chooses a file; the window holds names, sizes and the ids MAIN gave.
 *
 * Apart from the models' own store, whose view every push replaces whole. Every read carries a number, so an answer the
 * user no longer waits for (another search, another repository, the search left) changes nothing.
 */

interface HubResults {
  /** The words that were sent (a pasted link reads as its repository). */
  readonly words: string
  readonly sort: HubSort
  readonly results: readonly LocalEnhancerHubListing[]
  /** Repositories read and not shown: they hold no model to chat with, or ask for an account. */
  readonly leftOut: number
  readonly more: boolean
}

interface HubOpened {
  readonly repository: string
  /** Null while it is read, and when it could not be. */
  readonly view: LocalEnhancerHubRepository | null
  readonly error: string | null
}

interface LocalEnhancerHubState {
  words: string
  sort: HubSort
  results: HubResults | null
  searching: boolean
  loadingMore: boolean
  searchError: string | null
  opened: HubOpened | null
  /** The choice whose file is being checked before its download. */
  checking: string | null
  /** The app's sentence for the last choice that was refused, or that changed. */
  choiceError: string | null
  setWords: (words: string) => void
  /** Chooses the order; a search already shown is asked again in it. */
  setSort: (sort: HubSort) => void
  search: () => Promise<void>
  more: () => Promise<void>
  open: (repository: string) => Promise<void>
  /** Back to the results. */
  close: () => void
  /** Checks a choice and queues its download; answers whether it was queued. */
  choose: (choiceId: string) => Promise<boolean>
  /** Stops what is being read or checked (the search was left). A download goes on. */
  stop: () => void
}

export const useLocalEnhancerHubStore = create<LocalEnhancerHubState>((set, get) => {
  let searchRead = 0
  let openRead = 0
  let choiceRead = 0
  /** The words the user last searched for: a new order asks for these again, never for what is only typed. */
  let asked: string | null = null

  const ask = async (words: string): Promise<void> => {
    leaveChoice()
    asked = words
    const read = ++searchRead
    // A repository still being read is left with the results it was opened from.
    openRead += 1
    set({ searching: true, loadingMore: false, searchError: null, opened: null, choiceError: null })
    try {
      const page = await window.api.localEnhancer.hubSearch(words, get().sort)
      if (read === searchRead) set({ results: page, searching: false })
    } catch (cause) {
      if (read === searchRead) set({ results: null, searchError: ipcMessage(cause), searching: false })
    }
  }

  /** The check of a choice ends when its repository is left: its outcome would have nowhere to be shown. */
  const leaveChoice = (): void => {
    if (get().checking === null) return
    choiceRead += 1
    set({ checking: null })
    void window.api.localEnhancer.hubStop().catch(() => undefined)
  }

  return {
    words: '',
    sort: 'downloads',
    results: null,
    searching: false,
    loadingMore: false,
    searchError: null,
    opened: null,
    checking: null,
    choiceError: null,

    setWords: (words) => set({ words }),

    setSort: (sort) => {
      set({ sort })
      if (asked !== null) void ask(asked)
    },

    search: async () => {
      const { words } = get()
      if (words.trim().length > 0) await ask(words)
    },

    more: async () => {
      const before = get().results
      if (before === null || !before.more || get().loadingMore || get().searching) return
      const read = searchRead
      const opening = openRead
      set({ loadingMore: true, searchError: null })
      try {
        const page = await window.api.localEnhancer.hubMore()
        if (read !== searchRead) return
        // The next page may name a repository again when the order moved meanwhile.
        const known = new Set(before.results.map((one) => one.repository))
        set({
          loadingMore: false,
          results: {
            ...before,
            results: [...before.results, ...page.results.filter((one) => !known.has(one.repository))],
            leftOut: before.leftOut + page.leftOut,
            more: page.more
          }
        })
      } catch (cause) {
        // Opening a repository meanwhile replaces this read, which is no failure to speak of: the page can be asked again.
        if (read === searchRead) set({ loadingMore: false, ...(opening === openRead ? { searchError: ipcMessage(cause) } : {}) })
      }
    },

    open: async (repository) => {
      leaveChoice()
      const read = ++openRead
      set({ opened: { repository, view: null, error: null }, choiceError: null })
      try {
        const view = await window.api.localEnhancer.hubRepository(repository)
        if (read === openRead) set({ opened: { repository, view, error: null } })
      } catch (cause) {
        if (read === openRead) set({ opened: { repository, view: null, error: ipcMessage(cause) } })
      }
    },

    close: () => {
      leaveChoice()
      openRead += 1
      set({ opened: null, choiceError: null })
    },

    choose: async (choiceId) => {
      const { opened, checking } = get()
      if (opened?.view === null || opened === null || checking !== null) return false
      const read = ++choiceRead
      const repository = opened.view.listing.repository
      set({ checking: choiceId, choiceError: null })
      const stillOpen = (): boolean => get().opened?.view?.listing.repository === repository
      try {
        const result = await window.api.localEnhancer.hubDownload(repository, choiceId)
        useLocalEnhancerModelsStore.setState({ view: result.view })
        // Asked once: a repository that was renamed answers under its new name.
        const shown = read === choiceRead && stillOpen()
        if (shown) set({ opened: { ...opened, view: result.repository } })
        if (result.changed && shown) set({ choiceError: 'The files in that repository changed since they were shown. This is what it holds now: choose again.' })
        return !result.changed
      } catch (cause) {
        if (read === choiceRead && stillOpen()) set({ choiceError: ipcMessage(cause) })
        return false
      } finally {
        if (read === choiceRead) set({ checking: null })
      }
    },

    stop: () => {
      const { searching, loadingMore, opened, checking } = get()
      if (!searching && !loadingMore && checking === null && opened?.view !== null) return
      searchRead += 1
      openRead += 1
      choiceRead += 1
      // A first search that was stopped is not asked again by a new order.
      if (searching && get().results === null) asked = null
      set({ searching: false, loadingMore: false, checking: null, ...(opened?.view === null ? { opened: null } : {}) })
      void window.api.localEnhancer.hubStop().catch(() => undefined)
    }
  }
})
