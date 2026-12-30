import { create } from 'zustand'
import { useChatStore } from './chat'

/** What the Chat page shows: the prompt writer, or the page that says where the agent is. */
export type ChatMode = 'writer' | 'agent'

interface ChatModeState {
  mode: ChatMode
  setMode: (mode: ChatMode) => void
}

export const useChatModeStore = create<ChatModeState>((set) => ({
  mode: 'writer',
  setMode: (mode) => set({ mode })
}))

/** Opens a conversation and shows the prompt writer. */
export async function openWriterConversation(id: string): Promise<void> {
  useChatModeStore.getState().setMode('writer')
  await useChatStore.getState().loadConversation(id)
}

/** Starts a new conversation and shows the prompt writer. */
export function startNewConversation(options: { keepUploads: boolean } = { keepUploads: false }): void {
  useChatModeStore.getState().setMode('writer')
  useChatStore.getState().startNewChat(options)
}

/** Puts a prompt in the writer's message box, after what was typed there, and shows the prompt writer. It sends nothing. */
export function putInComposer(text: string): void {
  useChatModeStore.getState().setMode('writer')
  const { draft, setDraft } = useChatStore.getState()
  setDraft(draft.trim().length === 0 ? text : `${draft.trimEnd()}\n\n${text}`)
}
