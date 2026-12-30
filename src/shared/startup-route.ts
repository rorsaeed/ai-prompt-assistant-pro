import { APP_TAB_ROUTES, AppTabs } from './app-tabs'
import type { StartupTab } from './config'

/**
 * The route the app opens on. `home`, the default, opens Home. `last` opens the recorded tab route, but only when it is
 * one of the nine tabs' routes: the Settings page, an unknown route or nothing recorded opens Home.
 */
export function startupRoute(startupTab: StartupTab, lastTabRoute: string | null | undefined): string {
  const home = APP_TAB_ROUTES[AppTabs.home] ?? '/'
  if (startupTab !== 'last') return home
  if (typeof lastTabRoute !== 'string') return home
  return isTabRoute(lastTabRoute) ? lastTabRoute : home
}

/** True for exactly the nine tabs' routes. */
export function isTabRoute(route: string): boolean {
  return APP_TAB_ROUTES.includes(route)
}
