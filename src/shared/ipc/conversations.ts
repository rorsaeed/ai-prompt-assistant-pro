import { z } from 'zod'
import { chatConversationStatsSchema, conversationSchema, messageSchema } from '../models'

/** Chat conversations: listing, search, load/save, and per-conversation state. */
export const CONVERSATION_CHANNELS = {
  convList: 'conv:list',
  convSearch: 'conv:search',
  convLoad: 'conv:load',
  convSave: 'conv:save',
  convSummary: 'conv:summary',
  convRename: 'conv:rename',
  convDelete: 'conv:delete',
  convMove: 'conv:move',
  convReorder: 'conv:reorder',
  convSetPinned: 'conv:setPinned',
  convStats: 'conv:stats',
  convSnippets: 'conv:snippets',
} as const

export const convSaveSchema = z.object({
  chatId: z.string().nullable(),
  messages: z.array(messageSchema)
})

export const convSaveResultSchema = z.object({ id: z.string() })

export const convReorderSchema = z.object({
  orderedIds: z.array(z.string()),
  folderId: z.string().nullable()
})

export const convMoveSchema = z.object({
  id: z.string(),
  folderId: z.string().nullable()
})

export const convSetPinnedSchema = z.object({ id: z.string(), pinned: z.boolean() })

export const convRenameSchema = z.object({ id: z.string(), title: z.string() })

export const conversationListSchema = z.array(conversationSchema)
export const messageListSchema = z.array(messageSchema)
export const statsMapSchema = z.record(z.string(), chatConversationStatsSchema)
export const snippetMapSchema = z.record(z.string(), z.string())
