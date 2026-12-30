import { z } from 'zod'
import { configSchema, providerConfigSchema } from './config'

/**
 * Output schema for the redacted config that crosses the bridge. Split into its
 * own module so `ipc.ts` and `config.ts` do not form an import cycle.
 */
const redactedProviderSchema = providerConfigSchema
  .omit({ api_key: true })
  .extend({ has_api_key: z.boolean() })

export const redactedConfigLikeSchema = configSchema
  .omit({ providers: true, google_api_key: true })
  .extend({
    providers: z.record(z.string(), redactedProviderSchema),
    has_google_api_key: z.boolean(),
  })
