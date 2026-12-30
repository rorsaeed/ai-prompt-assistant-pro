import {
  IPC,
  svgGenerateResultSchema,
  svgGenerateSchema,
  svgOpenInBrowserSchema,
  svgSaveAnimationSchema,
  svgSavePngSchema,
  svgSaveSvgSchema,
  svgSaveVideoSchema
} from '@shared/ipc'
import { SvgGenerationService } from '../svg-generation'
import type { IpcContext } from './context'
import { configuredTimeoutMs } from '@shared/request-limits'
import {
  booleanSchema,
  handle,
  nullableStringSchema,
  stringSchema,
  voidSchema,
  windowFor
} from './handle'

/** In-flight SVG generations, so Stop and Esc abort the real request. */
const activeSvgRuns = new Map<string, SvgGenerationService>()

/**
 * `_generateSvg`'s credential resolution,
 * moved into MAIN. Unlike Image and Video Studio this screen uses the **chat**
 * provider verbatim — `config.currentProvider` — so the config key is the
 * provider name itself, with no `*ProviderConfigName` mapping in between.
 */
function svgProviderApiKey(ctx: IpcContext, provider: string): string | null {
  // `config.getProviderApiKey(currentProvider)` (`:166`) — a missing entry is
  // null, and null is what the service's `_effectiveApiKey` falls back from.
  return ctx.config.get().providers[provider]?.api_key ?? null
}

export function registerSvgStudio(ctx: IpcContext): void {
  handle(IPC.svgGenerateCancel, stringSchema, voidSchema, (runId) => {
    activeSvgRuns.get(runId)?.cancel()
    activeSvgRuns.delete(runId)
  })

  handle(IPC.svgGenerate, svgGenerateSchema, svgGenerateResultSchema, async (request) => {
    const service = new SvgGenerationService({
      provider: request.provider,
      googleApiKey: ctx.config.get().google_api_key ?? null,
      apiKey: svgProviderApiKey(ctx, request.provider),
      baseUrl: ctx.config.get().providers[request.provider]?.api_base_url ?? null,
      // The user's SVG timeout, read as each request starts.
      configuredTimeoutMs: () => configuredTimeoutMs(ctx.config.get().request_timeout_seconds, 'svg'),
      ...(ctx.svgFetch === undefined ? {} : { fetchImpl: ctx.svgFetch })
    })
    activeSvgRuns.set(request.runId, service)
    try {
      const svgContent = await service.generateSvg({
        prompt: request.prompt,
        model: request.model,
        isAnimated: request.isAnimated,
        imageFilePath: request.referenceImagePath
      })
      return { svgContent }
    } finally {
      activeSvgRuns.delete(request.runId)
    }
  })

  handle(IPC.svgSaveSvg, svgSaveSvgSchema, nullableStringSchema, ({ contents, suggestedName }, event) =>
    ctx.svgExports.saveSvg(windowFor(event), contents, suggestedName)
  )
  handle(IPC.svgSavePng, svgSavePngSchema, nullableStringSchema, ({ pngBase64, suggestedName }, event) =>
    ctx.svgExports.savePng(windowFor(event), pngBase64, suggestedName)
  )
  handle(
    IPC.svgSaveAnimation,
    svgSaveAnimationSchema,
    nullableStringSchema,
    ({ kind, frames, suggestedName }, event) =>
      ctx.svgExports.saveAnimation(windowFor(event), kind, frames, suggestedName)
  )
  handle(
    IPC.svgSaveVideo,
    svgSaveVideoSchema,
    nullableStringSchema,
    ({ format, frames, frameRate, suggestedName }, event) =>
      ctx.svgExports.saveVideo(windowFor(event), format, frames, frameRate, suggestedName)
  )
  handle(IPC.svgOpenInBrowser, svgOpenInBrowserSchema, booleanSchema, ({ svgContent }) =>
    ctx.svgExports.openAnimationInBrowser(svgContent)
  )
}

/** Cancels every in-flight SVG generation. */
export function cancelAllSvgRuns(): void {
  for (const service of activeSvgRuns.values()) {
    try {
      // `dispose`'s `_activeSvgService?.cancel('Screen disposed')`
      // — the window going away is the same
      // event, one level up.
      service.cancel('Screen disposed')
    } catch {
      // Same per-step swallow.
    }
  }
  activeSvgRuns.clear()
}
