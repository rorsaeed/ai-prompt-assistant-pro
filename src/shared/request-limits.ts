import { z } from 'zod'

/**
 * The Settings page's Advanced section: how long MAIN waits on a provider, and
 * how many Storyboard shots it analyses at once. MAIN reads both from the live config at the
 * moment a request or a run starts, so a change applies to the next one without a restart.
 *
 * Every default is the value the app always used — the ported Dart figures — so a user who
 * never opens the section notices nothing.
 */

/** The four request timeouts, in the order the section lists them. */
export const REQUEST_TIMEOUT_KINDS = ['chat', 'svg'] as const
export type RequestTimeoutKind = (typeof REQUEST_TIMEOUT_KINDS)[number]

/**
 * What applies while a field is `null`, in seconds: `APIClient`'s `connectTimeout` /
 * `receiveTimeout` (chat, 300 s), the image service's 120 s, the video service's 300 s
 * (OmniRoute's synchronous render keeps its own 30 minutes) and SVG Studio's 300 s.
 */
export const DEFAULT_REQUEST_TIMEOUT_SECONDS: Readonly<Record<RequestTimeoutKind, number>> = {
  chat: 300,
  svg: 300
}

/** The whole seconds a user may set for each, inclusive. */
export const REQUEST_TIMEOUT_RANGES: Readonly<
  Record<RequestTimeoutKind, { readonly min: number; readonly max: number }>
> = {
  chat: { min: 30, max: 1800 },
  svg: { min: 30, max: 1800 }
}

/** One timeout as the user may set it: whole seconds inside its range. */
export function requestTimeoutFieldSchema(kind: RequestTimeoutKind): z.ZodNumber {
  const range = REQUEST_TIMEOUT_RANGES[kind]
  return z.number().int().min(range.min).max(range.max)
}

/**
 * `request_timeout_seconds` as stored: a field that is missing, not a whole number or out of
 * its range reads as `null`, which is the default.
 */
export const requestTimeoutSecondsSchema = z.object({
  chat: requestTimeoutFieldSchema('chat').nullable().catch(null),
  svg: requestTimeoutFieldSchema('svg').nullable().catch(null)
})
export type RequestTimeoutSeconds = z.infer<typeof requestTimeoutSecondsSchema>

/** Every timeout at its default. */
export function defaultRequestTimeouts(): RequestTimeoutSeconds {
  return { chat: null, svg: null }
}

/**
 * The timeout the user set for `kind`, in milliseconds, or `null` when they set none (the
 * caller then uses its own constant). A value outside the range is treated as none, so a hand-
 * edited config can never shorten a request below what the section allows.
 */
export function configuredTimeoutMs(
  settings: Partial<RequestTimeoutSeconds> | null | undefined,
  kind: RequestTimeoutKind
): number | null {
  const seconds = settings?.[kind]
  if (seconds === null || seconds === undefined) return null
  if (!requestTimeoutFieldSchema(kind).safeParse(seconds).success) return null
  return seconds * 1000
}
