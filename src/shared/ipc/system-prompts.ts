import { z } from 'zod'
import { systemPromptRecordSchema, systemPromptUsageSchema } from '../models'

/**
 * The predefined + custom system-prompt catalog and its usage counters.
 */
export const SYSTEM_PROMPT_CHANNELS = {
  promptsLoad: 'prompts:load',
  promptsSaveCustom: 'prompts:saveCustom',
  promptsDeleteCustom: 'prompts:deleteCustom',
  promptsSaveUsage: 'prompts:saveUsage'
} as const

export const promptsLoadResultSchema = z.object({
  predefined: z.record(z.string(), z.record(z.string(), systemPromptRecordSchema)),
  custom: z.record(z.string(), systemPromptRecordSchema),
  usage: systemPromptUsageSchema
})

export type PromptsLoadResult = z.infer<typeof promptsLoadResultSchema>

export const promptsSaveCustomSchema = z.object({
  name: z.string(),
  record: systemPromptRecordSchema
})
