import { useEffect } from 'react'
import { isTabRoute } from '@shared/startup-route'
import { useConfigStore } from '../../stores/config'

/** How long a tab must stay open before it is recorded: a quick run through the tabs writes once. */
export const LAST_TAB_ROUTE_DELAY_MS = 800

/**
 * Records the tab the user is on in `last_tab_route`, which "First tab: Last used"
 * opens at the next launch. Only the nine tabs' routes are recorded — never the Settings page —
 * and only when the route differs from what is stored, after the tab has stayed open a moment.
 */
export function useRecordLastTabRoute(pathname: string): void {
  const stored = useConfigStore((s) => s.config?.last_tab_route ?? null)
  const loaded = useConfigStore((s) => s.config !== null)
  useEffect(() => {
    if (!loaded || !isTabRoute(pathname) || pathname === stored) return
    const timer = setTimeout(() => {
      void useConfigStore
        .getState()
        .patch({ last_tab_route: pathname })
        .catch(() => undefined)
    }, LAST_TAB_ROUTE_DELAY_MS)
    return () => clearTimeout(timer)
  }, [loaded, pathname, stored])
}
