import '@testing-library/jest-dom/vitest'

/**
 * the frozen clock and pinned timezone are test-only. `TZ` is pinned in
 * the vitest process so date bucketing is reproducible on any machine.
 */
process.env['TZ'] = 'UTC'

/**
 * jsdom has no 2D canvas. Home's animated background asks for one every frame
 * and already no-ops when the context is null, but jsdom logs a "Not
 * implemented" error for each call, which buries real failures. Returning null
 * explicitly keeps the component on the same path without the noise.
 */
if (typeof HTMLCanvasElement !== 'undefined') {
  HTMLCanvasElement.prototype.getContext = (() =>
    null) as unknown as HTMLCanvasElement['getContext']
}
