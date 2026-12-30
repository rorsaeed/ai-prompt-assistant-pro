import { z } from 'zod'
import { APP_TAB_ROUTES } from './app-tabs'

/**
 * Notifications when long work finishes: the vocabulary MAIN's notifier and the
 * IPC share. A notification's words are the app's own, chosen from the kind and the outcome
 * alone, so no prompt, file name, path or model reply can reach Windows' notification history.
 */

/** What finished. Each is work that can outlast the user's attention. */
export const WORK_KINDS = ['bulk-analysis'] as const
export type WorkKind = (typeof WORK_KINDS)[number]

/** How it finished. A run the user cancelled is neither, and is not announced. */
export const WORK_OUTCOMES = ['success', 'failure'] as const
export type WorkOutcome = (typeof WORK_OUTCOMES)[number]

/**
 * The work the renderer runs itself and reports through `app.notifyWorkDone`.
 */
export const RENDERER_WORK_KINDS = ['bulk-analysis'] as const satisfies readonly WorkKind[]

/** Completions this close together are told in one notification ("3 tasks finished"). */
export const NOTIFY_COLLAPSE_WINDOW_MS = 3_000

/**
 * The tab each kind of work belongs to, which a click on its notification opens.
 */
export const WORK_KIND_ROUTES: Record<WorkKind, string> = {
  'bulk-analysis': '/bulk-analysis'
}

const WORK_TITLES: Record<WorkKind, Record<WorkOutcome, string>> = {
  'bulk-analysis': { success: 'Bulk Analysis finished', failure: 'Bulk Analysis failed' }
}

const WORK_PLACES: Record<WorkKind, string> = {
  'bulk-analysis': 'Bulk Analysis'
}

export interface NotificationText {
  readonly title: string
  readonly body: string
}

/** The fixed words for one finished piece of work. */
export function workNotificationText(kind: WorkKind, outcome: WorkOutcome): NotificationText {
  return { title: WORK_TITLES[kind][outcome], body: `${WORK_PLACES[kind]} · Click to open` }
}

/** The fixed words for several pieces of work told at once. */
export function collapsedNotificationText(count: number, failed: number): NotificationText {
  return {
    title: `${count} tasks finished`,
    body: failed === 0 ? 'Click to open the latest' : `${failed} failed · Click to open the latest`
  }
}

/** The test notification's words. */
export const TEST_NOTIFICATION_TEXT: NotificationText = {
  title: 'Notifications are working',
  body: 'You will see one like this when long work finishes'
}

/** A route a notification may open: one of the nine tabs', nothing else. */
export const notificationRouteSchema = z
  .string()
  .refine((route) => APP_TAB_ROUTES.includes(route), { message: 'not a tab route' })

/**
 * What a click on a notification asks the renderer to open: a tab, and for the agent the
 * conversation the work belongs to.
 */
export const notificationOpenSchema = z
  .object({
    route: notificationRouteSchema,
    conversationId: z.string().min(1).max(200).optional()
  })
  .strict()
export type NotificationOpen = z.infer<typeof notificationOpenSchema>
