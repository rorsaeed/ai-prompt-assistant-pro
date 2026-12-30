import type { Session } from 'electron'

/**
 * The page's permission requests, decided in MAIN for the default session. Electron's default grants whatever a page
 * asks for; this handler refuses everything (microphone, camera, screen, location, MIDI, USB …) but two permissions
 * the app's own page relies on: writing the clipboard (every Copy button uses `navigator.clipboard.writeText`) and a
 * video's full-screen button.
 */

/** The permissions the app's own page uses. */
const PAGE_PERMISSIONS: ReadonlySet<string> = new Set(['clipboard-sanitized-write', 'fullscreen'])

export interface PermissionAsk {
  permission: string
  /** The page that asks. */
  requestingUrl: string
}

/**
 * A page address reduced to what identifies the app's page: the file, or the dev server's origin and
 * path, without the hash route or a query. Null for anything else.
 */
function pageKey(raw: string): string | null {
  let url: URL
  try {
    url = new URL(raw)
  } catch {
    return null
  }
  if (url.protocol === 'file:') {
    let path: string
    try {
      path = decodeURIComponent(url.pathname)
    } catch {
      return null
    }
    // Windows paths are case-insensitive, and Chromium and Node may spell the drive differently.
    return `file:${path.replace(/\\/gu, '/').toLowerCase()}`
  }
  if (url.protocol === 'http:' || url.protocol === 'https:') {
    const path = url.pathname.replace(/\/index\.html$/u, '/')
    return `${url.origin}${path.length === 0 ? '/' : path}`
  }
  return null
}

/** Whether `url` is the app's own page, `appPage` (the address the window loads). */
export function isAppPageUrl(url: string, appPage: string): boolean {
  const asked = pageKey(url)
  return asked !== null && asked === pageKey(appPage)
}

/** The one decision, for a request and for a check alike. */
export function permissionAllowed(ask: PermissionAsk, appPage: string): boolean {
  if (!isAppPageUrl(ask.requestingUrl, appPage)) return false
  return PAGE_PERMISSIONS.has(ask.permission)
}

/** Installs the decision on a session: its requests and its synchronous checks. */
export function installPermissionHandlers(session: Session, appPage: string): void {
  session.setPermissionRequestHandler((webContents, permission, callback, details) => {
    const requestingUrl = details.requestingUrl.length > 0 ? details.requestingUrl : webContents.getURL()
    callback(permissionAllowed({ permission, requestingUrl }, appPage))
  })
  session.setPermissionCheckHandler((webContents, permission, _origin, details) => {
    // A check need not say which page asks; the page of the contents that asks is then the one.
    const requestingUrl = details.requestingUrl ?? webContents?.getURL() ?? ''
    return permissionAllowed({ permission, requestingUrl }, appPage)
  })
}
