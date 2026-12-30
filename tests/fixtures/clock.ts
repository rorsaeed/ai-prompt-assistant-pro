import type { Clock } from '@shared/clock'

function fixedClock(instant: Date): Clock {
  const ms = instant.getTime()
  return { now: () => new Date(ms), nowMs: () => ms }
}

/**
 * The single frozen instant every deterministic test uses (Phase 1 plan,
 * determinism requirement 1). Fixture timestamps are expressed as offsets from
 * it so D-31's elapsed-24h bucketing lands in the same bucket every run.
 */
export const FROZEN_INSTANT = new Date('2026-08-08T12:00:00.000Z')

export const testClock: Clock = fixedClock(FROZEN_INSTANT)

/** Offset helper: `daysBefore(3)` is three days before the frozen instant. */
export function daysBefore(days: number): Date {
  return new Date(FROZEN_INSTANT.getTime() - days * 86_400_000)
}

export function hoursBefore(hours: number): Date {
  return new Date(FROZEN_INSTANT.getTime() - hours * 3_600_000)
}
