import { useEffect } from 'react'
import { notificationOpenSchema } from '@shared/work-notifications'

/**
 * A clicked "work finished" notification. MAIN has already restored and focused the
 * window; this opens the tab the work belongs to. The target is checked again here: only one of the nine tab routes is ever navigated to.
 */
export function openNotificationTarget(target: unknown, navigate: (route: string) => void): boolean {
  const parsed = notificationOpenSchema.safeParse(target)
  if (!parsed.success) return false
  navigate(parsed.data.route)
  return true
}

/** Listens for clicked notifications while the shell is mounted. */
export function useNotificationOpen(navigate: (route: string) => void): void {
  useEffect(() => window.api.app.onNotificationOpen((target) => openNotificationTarget(target, navigate)), [navigate])
}
