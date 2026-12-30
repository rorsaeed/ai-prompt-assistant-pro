import { z } from 'zod'

/** Opening an external URL, or a mail client, from the system shell. */
export const SHELL_CHANNELS = {
  shellOpenExternal: 'shell:openExternal'
} as const

export const openExternalSchema = z.object({ url: z.string().url() })

/**
 * `_launchEmail` builds `Uri(scheme: 'mailto')`.
 * The renderer names an address, never a URL: MAIN builds the `mailto:` itself,
 * so `shell:openExternal`'s http/https-only rule stays absolute.
 */
