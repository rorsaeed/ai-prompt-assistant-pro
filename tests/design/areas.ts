import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

/**
 * Which renderer areas the design instruments hold to the new rules.
 *
 * Paths in `pending.json` and `waivers.json` are relative to `src/renderer/src/components`,
 * written with forward slashes and no leading or trailing slash: a folder (`"chat"`) or one
 * file (`"promptfill/BanksPanel.tsx"`, `"icons.tsx"`).
 */

export const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..')
export const RENDERER_ROOT = join(REPO_ROOT, 'src', 'renderer', 'src')
export const COMPONENTS_ROOT = join(RENDERER_ROOT, 'components')
export const DESIGN_DIR = join(REPO_ROOT, 'tests', 'design')

export const PENDING_FILE = join(DESIGN_DIR, 'pending.json')
export const WAIVERS_FILE = join(DESIGN_DIR, 'waivers.json')
export const USE_DESIGN_ALLOWLIST_FILE = join(DESIGN_DIR, 'use-design-allowlist.json')
export const TESTID_BASELINE_FILE = join(DESIGN_DIR, 'testid-baseline.json')

export interface ExemptEntry {
  readonly path: string
  readonly reason: string
}

export interface WaiverRegister {
  /** Folders or files exempt by design: never scanned. */
  readonly exempt: readonly ExemptEntry[]
  /** Exempt entries plus every per-line waiver comment under components/. Raised deliberately. */
  readonly total: number
}

const AREA_PATH = /^[A-Za-z0-9._-]+(?:\/[A-Za-z0-9._-]+)*$/

/** Problems with one area path's spelling, or [] when it is well formed and exists. */
export function areaPathProblems(entry: string, root = COMPONENTS_ROOT): string[] {
  if (!AREA_PATH.test(entry)) {
    return [`"${entry}" must be relative to components/, use forward slashes, and have no leading or trailing slash`]
  }
  if (!existsSync(join(root, ...entry.split('/')))) return [`"${entry}" does not exist under components/`]
  return []
}

/** True when `file` (relative, forward slashes) is `entry` or lies inside the folder `entry`. */
export function isUnder(file: string, entry: string): boolean {
  return file === entry || file.startsWith(`${entry}/`)
}

export function readPending(): string[] {
  const value: unknown = JSON.parse(readFileSync(PENDING_FILE, 'utf8'))
  if (!Array.isArray(value) || !value.every((v): v is string => typeof v === 'string')) {
    throw new Error('tests/design/pending.json must be a JSON array of strings')
  }
  return value
}

export function readWaiverRegister(): WaiverRegister {
  const value: unknown = JSON.parse(readFileSync(WAIVERS_FILE, 'utf8'))
  if (typeof value !== 'object' || value === null) throw new Error('tests/design/waivers.json must be an object')
  const record = value as { exempt?: unknown; total?: unknown }
  const exempt = Array.isArray(record.exempt) ? record.exempt : []
  const entries: ExemptEntry[] = exempt.map((e: unknown) => {
    const item = (typeof e === 'object' && e !== null ? e : {}) as { path?: unknown; reason?: unknown }
    return {
      path: typeof item.path === 'string' ? item.path : '',
      reason: typeof item.reason === 'string' ? item.reason : ''
    }
  })
  return { exempt: entries, total: typeof record.total === 'number' ? record.total : -1 }
}

export function readUseDesignAllowlist(): string[] {
  const value: unknown = JSON.parse(readFileSync(USE_DESIGN_ALLOWLIST_FILE, 'utf8'))
  if (!Array.isArray(value) || !value.every((v): v is string => typeof v === 'string')) {
    throw new Error('tests/design/use-design-allowlist.json must be a JSON array of strings')
  }
  return value
}

/** Every .ts / .tsx file under `root`, relative to it, with forward slashes, sorted. */
export function listSourceFiles(root: string): string[] {
  const out: string[] = []
  const walk = (dir: string, prefix: string): void => {
    for (const name of readdirSync(dir)) {
      const full = join(dir, name)
      const rel = prefix ? `${prefix}/${name}` : name
      if (statSync(full).isDirectory()) walk(full, rel)
      else if (/\.tsx?$/.test(name) && !name.endsWith('.d.ts')) out.push(rel)
    }
  }
  walk(root, '')
  return out.sort()
}
