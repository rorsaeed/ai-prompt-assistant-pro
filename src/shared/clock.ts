/**
 * Injectable clock seam for tests.
 *
 * Production keeps the real system clock; the frozen clock is used only by
 * deterministic tests and golden capture. The original reads `DateTime.now`
 * directly at 98 sites, which makes clock-derived text unmeasurable.
 */
export interface Clock {
  now(): Date
  nowMs(): number
}

export const systemClock: Clock = {
  now: () => new Date(),
  nowMs: () => Date.now()
}
