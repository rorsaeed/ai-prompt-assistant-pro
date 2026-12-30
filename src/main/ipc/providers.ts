import { z } from 'zod'
import {
  IPC,
  chatEventSchema,
  chatStartSchema,
  modelListSchema,
  pipelineRequestSchema,
  pipelineResultSchema,
  type ChatEvent,
  type PipelineResult
} from '@shared/ipc'

import { localEnhancerModelIdInUse, localEnhancerSettingsInUse } from '../local-enhancer-models'
import type { Message } from '@shared/models'
import { ApiClient, type LocalEnhancerOptions } from '../providers/api-client'
import { errorToString } from '../providers/errors'
import {
  runCoCreatorAnalyze,
  runCoCreatorRefine,
  type GraphUpdate
} from '../providers/pipelines'
import type { IpcContext } from './context'
import { configuredTimeoutMs } from '@shared/request-limits'
import { handle, stringSchema, voidSchema } from './handle'

import { LOCAL_ENHANCER_PROVIDER_ID } from '@shared/config'

/** In-flight chat runs, so Stop can abort the real request. */
const activeRuns = new Map<string, ApiClient>()

/**
 * The Local Enhancer needs three things no other provider does: the port the running
 * `llama-server` bound, the frame extractor and the auto-system-prompt rule the Chat screen applies.
 * All three are resolved here rather than sent from
 * the renderer, which never learns the server's URL.
 */
export function localEnhancerOptionsFor(
  ctx: IpcContext,
  messages: readonly Message[],
  /**
   * Bulk Analysis hard-codes `wan2gpGenerationOutputType: 'image'`
   * — unlike Chat, it never reads the live
   * "generation output type" setting, because it only ever analyses images.
   * Left undefined, Chat's own behaviour (the live config value) is unchanged.
   */
  generationOutputTypeOverride?: string,
  /** See `chatStartSchema.localEnhancerModel`. Omitted, the selected model is started. */
  modelOverride?: string
): LocalEnhancerOptions {
  const config = ctx.config.get()
  // `wan2gpCustomSystemPrompt: autoSystemPrompt ? '': currentPromptContent` —
  // with Auto on, `_generateWan2GP` picks the mode prompt itself. The renderer
  // already put `currentPromptContent` in the leading system message, so the
  // same string is recovered here instead of crossing the bridge twice.
  const systemMessage = messages.find((m) => m.role === 'system')
  return {
    server: ctx.localEnhancer.server,
    // `wan2gpEnsureServerFn:  => runtime.ensureServerReady(getWan2gpModelId)`
    //. The model is read
    // when the request runs, not when the client was built, so it is the one the user
    // has selected now. A studio that chose its own model starts that one,
    // the one its pre-flight loaded, read the way the selection is.
    ensureServer: () =>
      ctx.localEnhancer.ensureServerReady(
        modelOverride === undefined
          ? localEnhancerSettingsInUse(ctx.config.providerConfig(LOCAL_ENHANCER_PROVIDER_ID)).modelId
          : localEnhancerModelIdInUse([modelOverride])
      ),
    generationOutputType: generationOutputTypeOverride ?? config.generation_output_type,
    // Chat and Bulk Analysis both pass `true`.
    autoMode: true,
    customSystemPrompt: config.auto_system_prompt ? '' : (systemMessage?.content ?? ''),
    extractFrames: (videoPath, options, signal) =>
      ctx.ffmpeg.extractFramesEvenly(videoPath, options, signal),
  }
}

/**
 * The app's one way to build a chat client for a provider.
 */
export function clientFor(
  ctx: IpcContext,
  provider: string,
  messages: readonly Message[] = [],
  generationOutputTypeOverride?: string,
  localEnhancerModel?: string
): ApiClient {
  const config = ctx.config.get()
  return new ApiClient({
    provider,
    baseUrl: ctx.config.providerConfig(provider).api_base_url,
    providerConfig: ctx.config.providerConfig(provider),
    googleApiKey: config.google_api_key ?? null,
    ollamaKeepAlive: config.providers['Ollama']?.keep_alive ?? null,
    unloadAfterResponse: config.providers['LM Studio']?.unload_after_response ?? false,
    customProviderNames: new Set(Object.keys(config.custom_providers ?? {})),
    // The user's chat timeout, read as each request starts.
    configuredTimeoutMs: () => configuredTimeoutMs(ctx.config.get().request_timeout_seconds, 'chat'),
    ...(provider === LOCAL_ENHANCER_PROVIDER_ID
      ? {
          localEnhancer: localEnhancerOptionsFor(
            ctx,
            messages,
            generationOutputTypeOverride,
            localEnhancerModel
          )
        }
      : {})
  })
}

/**
 * One request against the Local Enhancer, from before it starts to after it ends.
 *
 * `local_enhancer_auto_unload` ("Auto-unload model after enhance") frees the model when the last
 * request in flight ends, whether it was answered, failed or stopped
 * (the unload in `_generateWan2GP`'s `finally`); the next
 * request starts it again through `ensureServer`. The setting is read when the request
 * ends, so turning it off mid-answer keeps the model. For any other provider this does
 * nothing.
 *
 * It was honoured here before the Dart did, but only after an answer that was
 * neither failed nor stopped, and nothing brought the model back: with the setting on,
 * every request after the first failed with "Local Enhancer is not running".
 */
export function beginLocalEnhancerRequest(
  ctx: IpcContext,
  provider: string
): (client: ApiClient) => Promise<void> {
  if (provider !== LOCAL_ENHANCER_PROVIDER_ID) return async () => undefined
  const end = ctx.localEnhancer.beginRequest()
  return (client) =>
    end({
      cancelled: client.isCancelled,
      autoUnload: localEnhancerSettingsInUse(ctx.config.providerConfig(LOCAL_ENHANCER_PROVIDER_ID)).autoUnload
    })
}

export function registerProviders(ctx: IpcContext): void {
  handle(IPC.providerListModels, z.object({ provider: z.string() }), modelListSchema, ({ provider }) =>
    clientFor(ctx, provider).listModels()
  )

  handle(IPC.providerChatCancel, stringSchema, voidSchema, (runId) => {
    activeRuns.get(runId)?.cancel()
    activeRuns.delete(runId)
  })

  handle(IPC.providerChatStart, chatStartSchema, voidSchema, (request, event) => {
    const client = clientFor(
      ctx,
      request.provider,
      request.messages,
      request.generationOutputType,
      request.localEnhancerModel
    )
    activeRuns.set(request.runId, client)
    const endLocalEnhancerRequest = beginLocalEnhancerRequest(ctx, request.provider)
    const sender = event.sender

    const emit = (payload: ChatEvent): void => {
      if (sender.isDestroyed()) return
      sender.send(IPC.providerChatEvent, chatEventSchema.parse(payload))
    }

    void (async () => {
      try {
        for await (const chunk of client.streamChat({
          model: request.model,
          messages: request.messages,
          imagePaths: request.imagePaths,
          videoPaths: request.videoPaths,
          // Chat start is the one caller that shows reasoning, so a CLI engine's
          // arrives inline as `<think>…</think>` here and nowhere else.
          includeReasoning: true
        })) {
          emit({ kind: 'chunk', runId: request.runId, text: chunk })
        }
        // `client.lastGenerationStats`: only the
        // Local Enhancer and a CLI engine that reported usage set one,
        // and only after a completed answer.
        const stats = client.lastGenerationStats
        if (stats !== null && !client.isCancelled) {
          emit({
            kind: 'stats',
            runId: request.runId,
            stats: {
              tokensPerSecond: stats.tokensPerSecond ?? null,
              completionTokens: stats.completionTokens ?? null,
              durationSeconds: stats.durationSeconds ?? null,
              stopReason: stats.stopReason ?? null
            }
          })
        }
        emit(
          client.isCancelled
            ? { kind: 'cancelled', runId: request.runId }
            : { kind: 'done', runId: request.runId }
        )
      } catch (error) {
        if (client.isCancelled) emit({ kind: 'cancelled', runId: request.runId })
        else emit({ kind: 'error', runId: request.runId, message: errorToString(error) })
      } finally {
        activeRuns.delete(request.runId)
        // After the terminal event, so freeing the model never delays the answer.
        await endLocalEnhancerRequest(client)
      }
    })()
  })

  handle(IPC.providerPipeline, pipelineRequestSchema, pipelineResultSchema, async (request) => {
    const client = clientFor(ctx, request.provider)
    activeRuns.set(request.runId, client)
    // One request for the whole pipeline: its stages share the server, and the model is
    // freed once, after the last of them.
    const endLocalEnhancerRequest = beginLocalEnhancerRequest(ctx, request.provider)
    try {
      return await runPipeline(client, request)
    } finally {
      activeRuns.delete(request.runId)
      await endLocalEnhancerRequest(client)
    }
  })
}

async function runPipeline(
  client: ApiClient,
  request: z.infer<typeof pipelineRequestSchema>
): Promise<PipelineResult> {
  switch (request.kind) {
    case 'coCreatorAnalyze': {
      const result = await runCoCreatorAnalyze(client, {
        model: request.model,
        prompt: request.prompt,
        mode: request.mode,
        imagePaths: request.imagePaths
      })
      return { kind: 'coCreatorAnalyze', ...result }
    }
    case 'coCreatorRefine': {
      const prompt = await runCoCreatorRefine(client, {
        model: request.model,
        originalPrompt: request.originalPrompt,
        clarifications: request.clarifications,
        graphUpdates: request.graphUpdates as unknown as GraphUpdate[]
      })
      return { kind: 'coCreatorRefine', prompt }
    }
  }
}

/** Cancels every in-flight chat run — streaming and pipeline alike. */
export function cancelAllChatRuns(): void {
  for (const client of activeRuns.values()) {
    try {
      client.cancel()
    } catch {
      // Per-step swallow.
    }
  }
  activeRuns.clear()
}
