import { z } from 'zod'
import { messageSchema, modelInfoSchema } from '../models'

/**
 * Chat providers: model listing, the streaming chat run and its
 * `provider:chatEvent` push, and the multi-step pipelines that must run
 * main-side because every step issues its own credentialed request.
 */
export const PROVIDER_CHANNELS = {
  providerListModels: 'provider:listModels',
  providerChatStart: 'provider:chatStart',
  providerChatCancel: 'provider:chatCancel',
  providerChatEvent: 'provider:chatEvent',
  providerPipeline: 'provider:pipeline',
} as const
export const modelListSchema = z.array(modelInfoSchema)

export const chatStartSchema = z.object({
  runId: z.string(),
  provider: z.string(),
  model: z.string(),
  messages: z.array(messageSchema),
  imagePaths: z.array(z.string()).nullable(),
  videoPaths: z.array(z.string()).nullable(),
  /**
   * Overrides the live "generation output type" setting for the Local
   * Enhancer's `autoMode` branch. Bulk Analysis sends `'image'` unconditionally;
   * Chat omits this and gets the live config
   * value, unchanged.
   */
  generationOutputType: z.string().optional(),
  /**
   * The Local Enhancer model to start for this request, when a studio runs on a Local Enhancer
   * model of its own choosing (Bulk Analysis's own provider). Chat omits it, and
   * the model selected in the Local Enhancer's settings when the request runs is started, as
   * before.
   */
  localEnhancerModel: z.string().optional()
})

export type ChatStartRequest = z.infer<typeof chatStartSchema>

/**
 * `GenerationStats` — the llama.cpp timings block.
 * Only the Local Enhancer produces one; every other provider ends its run
 * without a `stats` event.
 */
export const generationStatsSchema = z.object({
  tokensPerSecond: z.number().nullable(),
  completionTokens: z.number().nullable(),
  durationSeconds: z.number().nullable(),
  stopReason: z.string().nullable()
})

export const chatEventSchema = z.discriminatedUnion('kind', [
  z.object({ kind: z.literal('chunk'), runId: z.string(), text: z.string() }),
  z.object({
    kind: z.literal('stats'),
    runId: z.string(),
    stats: generationStatsSchema
  }),
  z.object({ kind: z.literal('done'), runId: z.string() }),
  z.object({ kind: z.literal('error'), runId: z.string(), message: z.string() }),
  z.object({ kind: z.literal('cancelled'), runId: z.string() })
])

export type ChatEvent = z.infer<typeof chatEventSchema>

/**
 * Multi-step Chat pipelines that must run entirely main-side because each step
 * issues its own credentialed request: the co-creator's analyzer and its refinement. The renderer supplies intent, never a URL.
 */
export const pipelineRequestSchema = z.discriminatedUnion('kind', [
  z.object({
    kind: z.literal('coCreatorAnalyze'),
    runId: z.string(),
    provider: z.string(),
    model: z.string(),
    prompt: z.string(),
    mode: z.enum(['image', 'video', 'story']),
    imagePaths: z.array(z.string()).nullable()
  }),
  z.object({
    kind: z.literal('coCreatorRefine'),
    runId: z.string(),
    provider: z.string(),
    model: z.string(),
    originalPrompt: z.string(),
    clarifications: z.array(z.object({ question: z.string(), answer: z.string() })),
    graphUpdates: z.array(z.record(z.string(), z.unknown()))
  })
])

export type PipelineRequest = z.infer<typeof pipelineRequestSchema>

export const pipelineResultSchema = z.discriminatedUnion('kind', [
  z.object({
    kind: z.literal('coCreatorAnalyze'),
    beliefGraph: z.record(z.string(), z.unknown()),
    clarifications: z.array(z.record(z.string(), z.unknown()))
  }),
  z.object({ kind: z.literal('coCreatorRefine'), prompt: z.string() })
])

export type PipelineResult = z.infer<typeof pipelineResultSchema>
