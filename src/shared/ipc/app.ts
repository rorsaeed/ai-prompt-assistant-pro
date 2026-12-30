import { z } from 'zod'
import { RENDERER_WORK_KINDS, WORK_OUTCOMES } from '../work-notifications'

/**
 * Application metadata, and what the shell asks MAIN for at launch. The renderer sends intent and reads a result.
 */
export const APP_CHANNELS = {
  appVersion: 'app:version',
  /** "Start with Windows" — the operating system's login item, read and set by MAIN. */
  appLoginItem: 'app:loginItem',
  appSetLoginItem: 'app:setLoginItem',
  /**
   * Notifications when long work finishes. The renderer reports the work it runs
   * itself (a kind and an outcome, never text), asks for a test, and hears which tab a clicked
   * notification opens (an event).
   */
  appNotifyWorkDone: 'app:notifyWorkDone',
  appTestNotification: 'app:testNotification',
  appNotificationOpen: 'app:notificationOpen'
} as const

/**
 * "Start with Windows". `available` is false except on a build the installer put in
 * place, and then `reason` says why in one line; `enabled` is what the operating system says
 * (or, under `APA_APP_DATA_ROOT`, what was last asked for).
 */
export const loginItemStatusSchema = z.object({
  available: z.boolean(),
  enabled: z.boolean(),
  reason: z.string().nullable()
})

export type LoginItemStatus = z.infer<typeof loginItemStatusSchema>

/**
 * The renderer's own long work finished. A kind it runs itself and an outcome:
 * nothing else, so no text can reach a notification from here.
 */
export const workDoneReportSchema = z
  .object({
    kind: z.enum(RENDERER_WORK_KINDS),
    outcome: z.enum(WORK_OUTCOMES)
  })
  .strict()

export type WorkDoneReport = z.infer<typeof workDoneReportSchema>

/** Whether the test notification was shown (false where Windows has none). */
export const testNotificationResultSchema = z.object({ shown: z.boolean() })

export type TestNotificationResult = z.infer<typeof testNotificationResultSchema>

/** What a clicked notification opens — one of the nine tab routes, and a conversation. */
export { notificationOpenSchema, type NotificationOpen } from '../work-notifications'
