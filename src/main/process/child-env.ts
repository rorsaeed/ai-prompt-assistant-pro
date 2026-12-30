import { ChildEnvironmentError } from './errors'

/**
 * The environment an external CLI is started with (decision 6).
 *
 * It is an allow-list, never `process.env` whole: system, profile, temp, `PATH`, proxy and CA
 * variables, the same set the probes ran every CLI with (the measurements,
 * *How the probes run*). On top of it a deny rule drops `ELECTRON_*`, `APA_*`, `CLAUDECODE`,
 * `CODEX_*` and every `*_API_KEY` / `*_TOKEN`, and that rule also binds what a caller adds: an
 * engine uses its own sign-in and never silently bills an API key that happens to be set.
 *
 * Windows looks environment names up case-insensitively, so matching here is case-insensitive
 * too, and the result carries each allowed variable under one canonical spelling (`PATH`, not
 * `Path` and `PATH` side by side).
 */

/** The allowed variables, in their canonical spelling. */
export const CHILD_ENV_ALLOWED: readonly string[] = [
  // System
  'SystemRoot',
  'SystemDrive',
  'windir',
  'ComSpec',
  'PATHEXT',
  'PATH',
  'OS',
  'PROCESSOR_ARCHITECTURE',
  'PROCESSOR_IDENTIFIER',
  'NUMBER_OF_PROCESSORS',
  'COMPUTERNAME',
  'ProgramData',
  'ProgramFiles',
  'ProgramFiles(x86)',
  'ProgramW6432',
  'CommonProgramFiles',
  'CommonProgramFiles(x86)',
  'CommonProgramW6432',
  'PUBLIC',
  'ALLUSERSPROFILE',
  // Profile
  'USERPROFILE',
  'USERNAME',
  'USERDOMAIN',
  'HOMEDRIVE',
  'HOMEPATH',
  'APPDATA',
  'LOCALAPPDATA',
  // Temp
  'TEMP',
  'TMP',
  // Proxy
  'HTTP_PROXY',
  'HTTPS_PROXY',
  'NO_PROXY',
  'ALL_PROXY',
  // Certificate authorities
  'NODE_EXTRA_CA_CERTS',
  'NODE_USE_SYSTEM_CA',
  'SSL_CERT_FILE',
  'SSL_CERT_DIR',
  'REQUESTS_CA_BUNDLE'
]

const ALLOWED_BY_KEY = new Map(CHILD_ENV_ALLOWED.map((name) => [name.toUpperCase(), name]))

/** True for a variable no child may ever receive, whoever asks for it. */
export function isDeniedChildVariable(name: string): boolean {
  const upper = name.toUpperCase()
  return (
    upper.startsWith('ELECTRON_') ||
    upper.startsWith('APA_') ||
    upper === 'CLAUDECODE' ||
    upper.startsWith('CODEX_') ||
    upper.endsWith('_API_KEY') ||
    upper.endsWith('_TOKEN')
  )
}

declare const childEnvironmentBrand: unique symbol

/**
 * An environment built by {@link buildChildEnvironment}. The brand is what keeps the launcher
 * from accepting `process.env` or a hand-made object: there is no other way to obtain one.
 */
export type ChildEnvironment = Readonly<Record<string, string>> & {
  readonly [childEnvironmentBrand]: true
}

export interface ChildEnvironmentOptions {
  /** The environment the allow-list reads from. Defaults to `process.env`. */
  base?: NodeJS.ProcessEnv
  /** Replaces `PATH` (for example with {@link freshWindowsPath}'s result). */
  path?: string
  /**
   * Further variables copied from `base` when set there, such as a CLI's home-relocating
   * variable the user may have set globally. Still subject to the deny rule.
   */
  inherit?: readonly string[]
  /**
   * Variables the caller sets explicitly (a server password, an auto-update switch). Still
   * subject to the deny rule; a denied name throws rather than being silently dropped, so a
   * caller's mistake is found by its test, not by a user's bill.
   */
  extra?: Readonly<Record<string, string>>
}

function lookup(base: NodeJS.ProcessEnv, name: string): string | undefined {
  const direct = base[name]
  if (direct !== undefined) return direct
  const upper = name.toUpperCase()
  for (const [key, value] of Object.entries(base)) {
    if (key.toUpperCase() === upper && value !== undefined) return value
  }
  return undefined
}

function setCanonical(result: Record<string, string>, name: string, value: string): void {
  const upper = name.toUpperCase()
  for (const key of Object.keys(result)) {
    if (key.toUpperCase() === upper) delete result[key]
  }
  result[name] = value
}

/** Builds a child's environment: the allow-list, then `inherit`, then `path`, then `extra`. */
export function buildChildEnvironment(options: ChildEnvironmentOptions = {}): ChildEnvironment {
  const base = options.base ?? process.env
  const result: Record<string, string> = {}

  for (const name of CHILD_ENV_ALLOWED) {
    const value = lookup(base, name)
    if (value !== undefined) result[name] = value
  }

  for (const name of options.inherit ?? []) {
    if (isDeniedChildVariable(name)) {
      throw new ChildEnvironmentError(`The variable ${name} may not be passed to a CLI.`)
    }
    const value = lookup(base, name)
    if (value !== undefined) setCanonical(result, ALLOWED_BY_KEY.get(name.toUpperCase()) ?? name, value)
  }

  if (options.path !== undefined) setCanonical(result, 'PATH', options.path)

  for (const [name, value] of Object.entries(options.extra ?? {})) {
    if (isDeniedChildVariable(name)) {
      throw new ChildEnvironmentError(`The variable ${name} may not be passed to a CLI.`)
    }
    setCanonical(result, ALLOWED_BY_KEY.get(name.toUpperCase()) ?? name, value)
  }

  return Object.freeze(result) as ChildEnvironment
}
