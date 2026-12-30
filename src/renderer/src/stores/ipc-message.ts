/** A failed bridge call in the app's own words: Electron prefixes a handler's error with where it came from. */
export function ipcMessage(cause: unknown): string {
  const text = cause instanceof Error ? cause.message : String(cause)
  return text.replace(/^Error invoking remote method '[^']+': (?:[A-Za-z]*Error: )?/, '')
}
