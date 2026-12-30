import { z } from 'zod'

/** SVG Studio: generation and the SVG / PNG / animation / video exports. */
export const SVG_STUDIO_CHANNELS = {
  svgGenerate: 'svg:generate',
  svgGenerateCancel: 'svg:cancel',
  svgSaveSvg: 'svg:saveSvg',
  svgSavePng: 'svg:savePng',
  svgSaveAnimation: 'svg:saveAnimation',
  svgSaveVideo: 'svg:saveVideo',
  svgOpenInBrowser: 'svg:openInBrowser',
} as const

/**
 * One SVG generation. As on the image and video sides the renderer supplies
 * intent only — the **chat** provider's name (this screen reads
 * `ConfigProvider.currentProvider`), a model, a
 * prompt and a local reference path — and never a URL, a key or a header.
 */
export const svgGenerateSchema = z.object({
  runId: z.string(),
  provider: z.string(),
  model: z.string(),
  prompt: z.string(),
  isAnimated: z.boolean(),
  referenceImagePath: z.string().nullable()
})

export type SvgGenerateRequest = z.infer<typeof svgGenerateSchema>

export const svgGenerateResultSchema = z.object({ svgContent: z.string() })

export type SvgGenerateResult = z.infer<typeof svgGenerateResultSchema>

export const svgSaveSvgSchema = z.object({
  contents: z.string(),
  suggestedName: z.string()
})

export const svgSavePngSchema = z.object({
  /** Base64 PNG, no `data:` prefix — what the capture script hands back. */
  pngBase64: z.string(),
  suggestedName: z.string()
})

export const svgSaveAnimationSchema = z.object({
  kind: z.enum(['gif', 'apng']),
  frames: z.array(z.string()),
  suggestedName: z.string()
})

/**
 * `format` is a discriminant, not an argument list: MAIN owns both FFmpeg
 * argument vectors so nothing the renderer sends can reach the process.
 */
export const svgSaveVideoSchema = z.object({
  format: z.enum(['mp4', 'mov']),
  frames: z.array(z.string()),
  frameRate: z.number().int().positive(),
  suggestedName: z.string()
})

export const svgOpenInBrowserSchema = z.object({ svgContent: z.string() })
