import { join } from 'node:path'

/* Kept apart from `paths.ts`, which imports Electron, so a module that needs only this check does not. */

/**
 * True when `candidate` sits inside `root`. Used to path-validate every delete
 * before it becomes reachable — `deleteUploadedFile` is an unbounded delete
 * primitive in the original.
 */
export function isInside(root: string, candidate: string): boolean {
  const normalizedRoot = join(root, '.')
  const normalizedCandidate = join(candidate, '.')
  if (normalizedCandidate === normalizedRoot) return true
  const withSep = normalizedRoot.endsWith('\\') || normalizedRoot.endsWith('/')
    ? normalizedRoot
    : normalizedRoot + (process.platform === 'win32' ? '\\' : '/')
  return process.platform === 'win32'
    ? normalizedCandidate.toLowerCase().startsWith(withSep.toLowerCase())
    : normalizedCandidate.startsWith(withSep)
}
