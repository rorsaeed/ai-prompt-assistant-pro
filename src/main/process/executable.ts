

/**
 * How a program file is started: an `.exe` directly, a `.cmd` / `.bat` shim through the absolute
 * `cmd.exe` (Node refuses to spawn a batch file without a shell, and a shell is never used).
 */
export type ExecutableKind = 'exe' | 'cmd'

/** A program file the launcher can start. */
export interface ExecutableRef {
  /** Absolute path to the file. */
  readonly path: string
  readonly kind: ExecutableKind
}

function parseVersion(value: string): { core: number[]; pre: string[] } {
  const match = /(\d+(?:\.\d+)*)(?:[-+]?([0-9A-Za-z.-]+))?/.exec(value)
  if (match === null) return { core: [], pre: [] }
  const core = (match[1] ?? '').split('.').map((part) => Number.parseInt(part, 10))
  const suffix = match[2]
  return { core, pre: suffix === undefined || suffix === '' ? [] : suffix.split('.') }
}

/**
 * Orders two version strings: negative when `a` is older. Numeric components compare as numbers
 * (missing ones are 0); with equal cores a release is newer than a pre-release
 * (`0.170.0` > `0.170.0-alpha.3`), and two pre-releases compare identifier by identifier.
 */
export function compareVersions(a: string, b: string): number {
  const left = parseVersion(a)
  const right = parseVersion(b)
  const length = Math.max(left.core.length, right.core.length)
  for (let i = 0; i < length; i += 1) {
    const diff = (left.core[i] ?? 0) - (right.core[i] ?? 0)
    if (diff !== 0) return diff
  }
  if (left.pre.length === 0 || right.pre.length === 0) {
    return (left.pre.length === 0 ? 1 : 0) - (right.pre.length === 0 ? 1 : 0)
  }
  const preLength = Math.max(left.pre.length, right.pre.length)
  for (let i = 0; i < preLength; i += 1) {
    const l = left.pre[i]
    const r = right.pre[i]
    if (l === undefined) return -1
    if (r === undefined) return 1
    const ln = /^\d+$/.test(l) ? Number.parseInt(l, 10) : null
    const rn = /^\d+$/.test(r) ? Number.parseInt(r, 10) : null
    if (ln !== null && rn !== null) {
      if (ln !== rn) return ln - rn
    } else if (ln !== null) {
      return -1
    } else if (rn !== null) {
      return 1
    } else if (l !== r) {
      return l < r ? -1 : 1
    }
  }
  return 0
}
