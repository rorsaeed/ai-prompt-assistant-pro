import { create } from 'zustand'
import type { Attachment, Conversation, Message, UiMessage } from '@shared/models'

/**
 * Renderer state for Chat: ConversationProvider + GenerationStateProvider
 *
 * plus the composer state `_ChatScreenState` held locally.
 *
 * F-9 records that inactive tabs unmount in the original, so React Router's
 * normal route-swap semantics are correct. The two things that must survive a
 * tab switch — the composer draft and the scroll offset — live here, above the
 * router, which is what `AutomaticKeepAliveClientMixin` bought the Flutter
 * screen.
 */

interface ChatState {
  messages: UiMessage[]
  /** Changes when another conversation is opened or a new one started: its id may not, or not yet. */
  conversationEpoch: number
  currentChatId: string | null
  currentChatTitle: string | null
  uploadedFiles: Attachment[]
  uploadedVideos: Attachment[]
  lastUploadedFiles: Attachment[]
  lastUploadedVideos: Attachment[]

  /** Survives tab switches. */
  draft: string
  scrollTop: number
  coCreatorEnabled: boolean

  isGenerating: boolean
  isCancelled: boolean
  generationRunId: number
  activeRunId: string | null

  setDraft: (draft: string) => void
  setScrollTop: (value: number) => void
  setCoCreatorEnabled: (enabled: boolean) => void

  addMessage: (message: UiMessage) => void
  replaceMessage: (index: number, message: UiMessage) => void
  deleteMessage: (index: number) => void
  setMessages: (messages: UiMessage[]) => void

  loadConversation: (id: string) => Promise<void>
  autoSaveConversation: () => Promise<void>
  startNewChat: (options?: { keepUploads?: boolean }) => void
  renameConversation: (id: string, title: string) => Promise<void>
  deleteConversation: (id: string) => Promise<void>

  addUploadedFile: (sourcePath: string, name: string) => Promise<void>
  addUploadedVideo: (sourcePath: string, name: string) => Promise<void>
  removeUploadedFile: (index: number) => Promise<void>
  removeUploadedVideo: (index: number) => Promise<void>
  clearUploads: () => void

  setGenerating: (value: boolean, runId?: number) => number
  cancelGeneration: () => void
  setActiveRunId: (runId: string | null) => void
}

export const useChatStore = create<ChatState>((set, get) => ({
  messages: [],
  conversationEpoch: 0,
  currentChatId: null,
  currentChatTitle: null,
  uploadedFiles: [],
  uploadedVideos: [],
  lastUploadedFiles: [],
  lastUploadedVideos: [],

  draft: '',
  scrollTop: 0,
  coCreatorEnabled: false,

  isGenerating: false,
  isCancelled: false,
  generationRunId: 0,
  activeRunId: null,

  setDraft: (draft) => set({ draft }),
  setScrollTop: (value) => set({ scrollTop: value }),
  setCoCreatorEnabled: (enabled) => set({ coCreatorEnabled: enabled }),

  addMessage: (message) => set((state) => ({ messages: [...state.messages, message] })),

  replaceMessage: (index, message) =>
    set((state) => {
      if (index < 0 || index >= state.messages.length) return state
      const messages = [...state.messages]
      messages[index] = message
      return { messages }
    }),

  deleteMessage: (index) =>
    set((state) => {
      if (index < 0 || index >= state.messages.length) return state
      const messages = [...state.messages]
      messages.splice(index, 1)
      return { messages }
    }),

  setMessages: (messages) => set({ messages }),

  /** `ConversationProvider.loadConversation`. */
  loadConversation: async (id) => {
    const loaded = await window.api.conversations.load(id)
    const summaries = await window.api.conversations.summary(id)
    const summary: Conversation | undefined = summaries[0]

    // Extract images/videos from the loaded messages so "keep uploads" works.
    const lastUploadedFiles: Attachment[] = []
    const lastUploadedVideos: Attachment[] = []
    for (const message of loaded) {
      for (const image of message.images ?? []) {
        if (!lastUploadedFiles.some((f) => f.path === image.path)) {
          lastUploadedFiles.push(image)
        }
      }
      for (const video of message.videos ?? []) {
        if (!lastUploadedVideos.some((v) => v.path === video.path)) {
          lastUploadedVideos.push(video)
        }
      }
    }

    set((state) => ({
      messages: loaded,
      conversationEpoch: state.conversationEpoch + 1,
      currentChatId: id,
      currentChatTitle: summary?.title ?? 'Conversation',
      lastUploadedFiles,
      lastUploadedVideos,
      uploadedFiles: [],
      uploadedVideos: []
    }))
  },

  /** `ConversationProvider.autoSaveConversation`. */
  autoSaveConversation: async () => {
    const { messages, currentChatId, currentChatTitle } = get()
    if (messages.length === 0) return
    const persisted: Message[] = messages.map(stripTransient)
    const { id } = await window.api.conversations.save(currentChatId, persisted)
    let title = currentChatTitle
    if (title === null) {
      const summaries = await window.api.conversations.summary(id)
      title = summaries[0]?.title ?? 'New Chat'
    }
    set({ currentChatId: id, currentChatTitle: title })
  },

  /** `ConversationProvider.startNewChat`. */
  startNewChat: (options) =>
    set((state) => {
      const base = {
        messages: [] as UiMessage[],
        conversationEpoch: state.conversationEpoch + 1,
        currentChatId: null,
        currentChatTitle: null
      }
      if (options?.keepUploads !== true) {
        return { ...base, uploadedFiles: [], uploadedVideos: [] }
      }
      // Always restore from last uploads when keeping uploads.
      return {
        ...base,
        uploadedFiles:
          state.uploadedFiles.length === 0 && state.lastUploadedFiles.length > 0
            ? [...state.lastUploadedFiles]
            : state.uploadedFiles,
        uploadedVideos:
          state.uploadedVideos.length === 0 && state.lastUploadedVideos.length > 0
            ? [...state.lastUploadedVideos]
            : state.uploadedVideos
      }
    }),

  renameConversation: async (id, title) => {
    await window.api.conversations.rename(id, title)
    set((state) =>
      state.currentChatId === id ? { currentChatTitle: title } : state
    )
  },

  deleteConversation: async (id) => {
    await window.api.conversations.delete(id)
    if (get().currentChatId === id) get().startNewChat()
  },

  addUploadedFile: async (sourcePath, name) => {
    const [saved] = await window.api.files.storeImage(sourcePath, name)
    if (!saved) return
    set((state) => ({ uploadedFiles: [...state.uploadedFiles, saved] }))
  },

  addUploadedVideo: async (sourcePath, name) => {
    const [saved] = await window.api.files.storeVideo(sourcePath, name)
    if (!saved) return
    set((state) => ({ uploadedVideos: [...state.uploadedVideos, saved] }))
  },

  removeUploadedFile: async (index) => {
    const file = get().uploadedFiles[index]
    if (!file) return
    await window.api.files.deleteUploaded(file.path)
    set((state) => ({
      uploadedFiles: state.uploadedFiles.filter((_, i) => i !== index)
    }))
  },

  removeUploadedVideo: async (index) => {
    const video = get().uploadedVideos[index]
    if (!video) return
    await window.api.files.deleteUploaded(video.path)
    set((state) => ({
      uploadedVideos: state.uploadedVideos.filter((_, i) => i !== index)
    }))
  },

  clearUploads: () => set({ uploadedFiles: [], uploadedVideos: [] }),

  /** `GenerationStateProvider.setGenerating`. */
  setGenerating: (value, runId) => {
    const state = get()
    if (!value && runId !== undefined && runId !== state.generationRunId) {
      return state.generationRunId
    }
    if (value) {
      const next = state.generationRunId + 1
      set({ isGenerating: true, isCancelled: false, generationRunId: next })
      return next
    }
    set({ isGenerating: false, activeRunId: null })
    return state.generationRunId
  },

  /** `GenerationStateProvider.cancelGeneration`. */
  cancelGeneration: () => {
    const { activeRunId, generationRunId } = get()
    set({
      isCancelled: true,
      isGenerating: false,
      generationRunId: generationRunId + 1,
      activeRunId: null
    })
    if (activeRunId !== null) {
      // Routed straight to the main-side client so cancellation aborts the HTTP
      // request instead of waiting for the next chunk.
      void window.api.providers.cancelChat(activeRunId)
    }
  },

  setActiveRunId: (runId) => set({ activeRunId: runId })
}))

/** Transient fields are `includeToJson: false` and never persist. */
function stripTransient(message: UiMessage): Message {
  const { generationStats: _stats, ...rest } = message
  return rest
}

export { stripTransient }
