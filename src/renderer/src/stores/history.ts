import { create } from 'zustand'
import type { ChatConversationStats, Conversation, Folder } from '@shared/models'

/**
 * Renderer port of HistoryPanelProvider.
 *
 * The panel mounts at two different positions — a flex child on wide windows, a
 * drawer on narrow ones — so the lists live in a store rather than component
 * state; otherwise every breakpoint cross and every drawer open would refetch.
 */

interface HistoryState {
  conversations: Conversation[] | null
  folders: Folder[]
  expandedFolders: Set<string>
  stats: Record<string, ChatConversationStats>
  snippets: Record<string, string>
  searchQuery: string

  selectedIds: Set<string>
  selectionAnchor: string | null

  loadConversations: () => Promise<void>
  loadFolders: () => Promise<void>
  reloadAll: () => Promise<void>
  setSearchQuery: (query: string) => Promise<void>
  toggleFolderExpanded: (folderId: string) => void

  toggleSelected: (id: string) => void
  selectRangeTo: (id: string, visibleOrder: string[]) => void
  clearSelection: () => void
}

/**
 * Monotonic token guarding against out-of-order responses: the search bar
 * debounces, so two loads can be in flight and land in the wrong order.
 */
let conversationToken = 0

export const useHistoryStore = create<HistoryState>((set, get) => ({
  conversations: null,
  folders: [],
  expandedFolders: new Set<string>(),
  stats: {},
  snippets: {},
  searchQuery: '',
  selectedIds: new Set<string>(),
  selectionAnchor: null,

  loadConversations: async () => {
    const token = ++conversationToken
    const query = get().searchQuery
    const [result, stats, snippets] = await Promise.all([
      query.length === 0
        ? window.api.conversations.list()
        : window.api.conversations.search(query),
      window.api.conversations.stats(),
      window.api.conversations.snippets(query)
    ])
    if (token !== conversationToken) return

    set((state) => {
      // Drop ids that are no longer present, so a selection cannot outlive the
      // rows it refers to.
      const available = new Set(result.map((c) => c.id))
      const selectedIds = new Set([...state.selectedIds].filter((id) => available.has(id)))
      const anchor =
        state.selectionAnchor !== null && selectedIds.has(state.selectionAnchor)
          ? state.selectionAnchor
          : null
      return { conversations: result, stats, snippets, selectedIds, selectionAnchor: anchor }
    })
  },

  loadFolders: async () => {
    set({ folders: await window.api.folders.list() })
  },

  reloadAll: async () => {
    await Promise.all([get().loadConversations(), get().loadFolders()])
  },

  setSearchQuery: async (query) => {
    if (get().searchQuery === query) return
    set({ searchQuery: query })
    // Chat search re-queries storage: it matches message bodies, not just
    // titles, and that join only exists in SQL.
    await get().loadConversations()
  },

  toggleFolderExpanded: (folderId) =>
    set((state) => {
      const expanded = new Set(state.expandedFolders)
      if (!expanded.delete(folderId)) expanded.add(folderId)
      return { expandedFolders: expanded }
    }),

  toggleSelected: (id) =>
    set((state) => {
      const selected = new Set(state.selectedIds)
      if (!selected.delete(id)) selected.add(id)
      return { selectedIds: selected, selectionAnchor: id }
    }),

  /** Selects everything between the anchor and `id` in `visibleOrder`. */
  selectRangeTo: (id, visibleOrder) => {
    const { selectionAnchor } = get()
    if (selectionAnchor === null || selectionAnchor === id) {
      get().toggleSelected(id)
      return
    }
    const from = visibleOrder.indexOf(selectionAnchor)
    const to = visibleOrder.indexOf(id)
    if (from < 0 || to < 0) {
      get().toggleSelected(id)
      return
    }
    const start = Math.min(from, to)
    const end = Math.max(from, to)
    set((state) => {
      const selected = new Set(state.selectedIds)
      for (const item of visibleOrder.slice(start, end + 1)) selected.add(item)
      return { selectedIds: selected }
    })
  },

  clearSelection: () =>
    set((state) =>
      state.selectedIds.size === 0
        ? state
        : { selectedIds: new Set<string>(), selectionAnchor: null }
    )
}))

/**
 * `HistoryPanelProvider._trimAroundMatch`.
 * Centres a ~120 character window on the first match so a hit deep inside a long
 * message is visible rather than cut off before it.
 */
export function trimAroundMatch(text: string, query: string): string {
  const window = 120
  const collapsed = text.replace(/\s+/g, ' ').trim()
  if (collapsed.length <= window || query.length === 0) return collapsed

  const index = collapsed.toLowerCase().indexOf(query.toLowerCase())
  if (index < 0) return `${collapsed.slice(0, window)}…`

  const start = Math.min(Math.max(index - Math.floor(window / 3), 0), collapsed.length)
  const end = Math.min(Math.max(start + window, 0), collapsed.length)
  const leading = start > 0 ? '…' : ''
  const trailing = end < collapsed.length ? '…' : ''
  return `${leading}${collapsed.slice(start, end)}${trailing}`
}

export function snippetFor(state: HistoryState, conversationId: string): string | null {
  const snippet = state.snippets[conversationId]
  if (snippet === undefined) return null
  return trimAroundMatch(snippet, state.searchQuery)
}
