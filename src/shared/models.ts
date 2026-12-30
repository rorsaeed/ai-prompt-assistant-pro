import { z } from 'zod'

export const attachmentSchema = z.object({
  path: z.string(),
  name: z.string()
})

export type Attachment = z.infer<typeof attachmentSchema>

export const messageSchema = z.object({
  id: z.string(),
  role: z.string(),
  content: z.string(),
  displayContent: z.string(),
  model: z.string().nullish(),
  thinking: z.string().nullish(),
  images: z.array(attachmentSchema).nullish(),
  videos: z.array(attachmentSchema).nullish(),
  beliefGraphData: z.record(z.string(), z.unknown()).nullish(),
  clarificationsData: z.array(z.record(z.string(), z.unknown())).nullish()
})

export type Message = z.infer<typeof messageSchema>

/**
 * Transient message fields (`@JsonKey(includeFromJson: false, includeToJson: false)`
 *) — never persisted, never sent over IPC as part of a save.
 */
export interface GenerationStats {
  tokensPerSecond?: number | null
  completionTokens?: number | null
  durationSeconds?: number | null
  stopReason?: string | null
}

export interface UiMessage extends Message {
  generationStats?: GenerationStats | null
}

export const conversationSchema = z.object({
  id: z.string(),
  folderId: z.string().nullable(),
  title: z.string(),
  createdAt: z.number(),
  modifiedAt: z.number(),
  pinned: z.boolean(),
  /** The manual order (sort_order, ascending within a pin group). */
  sortOrder: z.number().optional()
})

export type Conversation = z.infer<typeof conversationSchema>

export const folderSchema = z.object({
  id: z.string(),
  parentId: z.string().nullable(),
  name: z.string(),
  createdAt: z.number()
})

export type Folder = z.infer<typeof folderSchema>

export const chatConversationStatsSchema = z.object({
  messageCount: z.number(),
  model: z.string().nullable()
})

export type ChatConversationStats = z.infer<typeof chatConversationStatsSchema>

export const modelInfoSchema = z.object({
  id: z.string(),
  name: z.string(),
  backends: z.array(z.string()).default([]),
  supportsImage: z.boolean().default(false),
  supportsVideo: z.boolean().default(false),
  supportsAudio: z.boolean().default(false),
  supportsThinking: z.boolean().default(false),
  defaultBackend: z.string().nullish()
})

export type ModelInfo = z.infer<typeof modelInfoSchema>

/** System prompt record as stored in system_prompts.json. */
export const systemPromptRecordSchema = z.object({
  content: z.string(),
  category: z.string(),
  types: z.array(z.string()),
  examples: z.array(z.string())
})

export type SystemPromptRecord = z.infer<typeof systemPromptRecordSchema>

export const systemPromptUsageSchema = z.object({
  favorites: z.array(z.string()),
  recent: z.array(z.string())
})

export type SystemPromptUsage = z.infer<typeof systemPromptUsageSchema>

export const universalPromptSchema = z.object({
  title: z.string(),
  description: z.string().nullable(),
  prompt: z.string(),
  images: z.array(z.string()),
  originalCategory: z.string().nullable(),
  /** Who posted the prompt, and where. */
  author: z.string().nullable(),
  sourceUrl: z.string().nullable()
})

export type UniversalPrompt = z.infer<typeof universalPromptSchema>

export const universalPromptDataSchema = z.object({
  title: z.string(),
  description: z.string(),
  totalPrompts: z.number(),
  /**
   * Insertion order matters: Home walks `groups.entries` and takes the first
   * four prompts of each group in order.
   * A JS object preserves string-key insertion order, which is what Dart's
   * `LinkedHashMap` gives the original.
   */
  groups: z.record(z.string(), z.array(universalPromptSchema))
})

export type UniversalPromptData = z.infer<typeof universalPromptDataSchema>
