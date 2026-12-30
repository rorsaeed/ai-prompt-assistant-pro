/**
 * A size in bytes as a person reads it (shared so MAIN's sentences and the
 * renderer's cards say the same number): `0 B`, `512 B`, `1.5 KB`, `12 MB`, `3.4 GB`, in steps of 1,024. Numerals
 * follow the locale (`Intl.NumberFormat`); the unit stays the app's English one.
 */

const UNITS = ['B', 'KB', 'MB', 'GB', 'TB'] as const

export function formatStorageBytes(bytes: number, locale?: string): string {
  let value = Math.max(0, bytes)
  let unit = 0
  while (value >= 1024 && unit < UNITS.length - 1) {
    value /= 1024
    unit += 1
  }
  const digits = unit === 0 || value >= 10 ? 0 : 1
  const shown = new Intl.NumberFormat(locale, { maximumFractionDigits: digits }).format(value)
  return `${shown} ${UNITS[unit] ?? 'TB'}`
}
