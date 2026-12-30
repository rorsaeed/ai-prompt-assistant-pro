import type { LoginItemStatus } from '@shared/ipc'

/**
 * "Start with Windows". The operating system's login item is the truth: there is
 * no config key, MAIN reads and writes it through Electron, and the switch shows what Windows
 * says.
 *
 * It is offered only on a build the installer put in place (`isInstalledBuild`): a login item
 * for an unpacked run or `dist/win-unpacked` would point Windows at a folder that is not the
 * user's app. And under `APA_APP_DATA_ROOT` — every e2e launch and test data root — the real
 * call is never made: the request is recorded in memory instead, and the recorded state is
 * what the switch reads back, so a test can toggle it and see the result without touching the
 * machine (the shape of the CLI engines' `isolation.ts`).
 */

export const LOGIN_ITEM_UNAVAILABLE_REASON = 'Available in the installed app'

/** The two operating-system calls, as Electron makes them. */
export interface LoginItemOs {
  readonly read: () => boolean
  readonly write: (openAtLogin: boolean) => void
}

export interface LoginItemServiceOptions {
  readonly os: LoginItemOs
  /** True only beside an `Uninstall *.exe` (`isInstalledBuild`). */
  readonly installed: boolean
  /** True under `APA_APP_DATA_ROOT`: requests are recorded, never sent to the system. */
  readonly isolated: boolean
}

export class LoginItemService {
  private readonly options: LoginItemServiceOptions
  private readonly requests: boolean[] = []

  constructor(options: LoginItemServiceOptions) {
    this.options = options
  }

  status(): LoginItemStatus {
    if (!this.options.installed) {
      return { available: false, enabled: false, reason: LOGIN_ITEM_UNAVAILABLE_REASON }
    }
    if (this.options.isolated) {
      return { available: true, enabled: this.requests.at(-1) ?? false, reason: null }
    }
    return { available: true, enabled: this.options.os.read(), reason: null }
  }

  /** Asks for the login item on or off, and answers with the state that resulted. */
  set(enabled: boolean): LoginItemStatus {
    if (!this.options.installed) return this.status()
    if (this.options.isolated) this.requests.push(enabled)
    else this.options.os.write(enabled)
    return this.status()
  }

  /** The seam a test reads: every request made while isolated, oldest first. */
  recordedRequests(): readonly boolean[] {
    return [...this.requests]
  }
}

/** True when the app data root is redirected (`APA_APP_DATA_ROOT`), as every test launch does. */
export function loginItemIsolated(env: NodeJS.ProcessEnv = process.env): boolean {
  const value = env['APA_APP_DATA_ROOT']
  return typeof value === 'string' && value.trim().length > 0
}

/** The uninstaller electron-builder's NSIS installer writes beside the program. */
const INSTALLED_UNINSTALLER_PATTERN = /^Uninstall .+\.exe$/i

/**
 * True when the running executable was put there by the installer: only such a build may start with
 * Windows. `list` names the files in a folder; a folder that cannot be read holds no uninstaller.
 */
export function isInstalledBuild(
  executablePath: string,
  list: (folder: string) => readonly string[]
): boolean {
  const end = Math.max(executablePath.lastIndexOf('\\'), executablePath.lastIndexOf('/'))
  // A bare file name has no folder to look in.
  if (end <= 0) return false
  try {
    return list(executablePath.slice(0, end)).some((name) =>
      INSTALLED_UNINSTALLER_PATTERN.test(name)
    )
  } catch {
    return false
  }
}
