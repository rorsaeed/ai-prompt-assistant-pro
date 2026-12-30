/**
 * The interface size: one zoom for the whole window, stored as `ui_zoom` in
 * `config.json` as a whole percentage.
 *
 * The renderer is sized in CSS pixels throughout, so text, icons, spacing and controls
 * all grow together; MAIN applies the value as the window's zoom factor
 * (`src/main/ui-zoom.ts`). The presets are what the pickers offer. Ctrl + wheel and
 * Ctrl + plus / minus move in steps of ten between the limits, so they can rest on a
 * value no preset names.
 */

export const UI_ZOOM_MIN = 80
export const UI_ZOOM_MAX = 200
export const UI_ZOOM_DEFAULT = 100
export const UI_ZOOM_STEP = 10

/** The sizes the pickers offer, ascending. */
export const UI_ZOOM_PRESETS = [90, 100, 110, 125, 150] as const

export type UiZoomDirection = 'in' | 'out'

/** A whole percentage inside the limits; anything that is not a number reads as the default. */
export function clampUiZoom(value: number): number {
  if (!Number.isFinite(value)) return UI_ZOOM_DEFAULT
  return Math.min(UI_ZOOM_MAX, Math.max(UI_ZOOM_MIN, Math.round(value)))
}

/**
 * The next size in a direction: the nearest multiple of the step beyond the current
 * one, so 125 goes up to 130 and down to 120, and a multiple moves a whole step.
 */
export function stepUiZoom(current: number, direction: UiZoomDirection): number {
  const from = clampUiZoom(current)
  const next =
    direction === 'in'
      ? Math.floor(from / UI_ZOOM_STEP) * UI_ZOOM_STEP + UI_ZOOM_STEP
      : Math.ceil(from / UI_ZOOM_STEP) * UI_ZOOM_STEP - UI_ZOOM_STEP
  return clampUiZoom(next)
}

/**
 * The gestures that change the size without a control, as they are written in the
 * shortcut sheet and the pickers' hint. MAIN matches them (`src/main/ui-zoom.ts`).
 */
export const UI_ZOOM_SHORTCUTS = {
  in: 'Ctrl+=',
  out: 'Ctrl+-',
  reset: 'Ctrl+0',
  wheel: 'Ctrl+Wheel'
} as const

/** How a size is written everywhere it is shown: `125%`. */
export function uiZoomLabel(percent: number): string {
  return `${String(percent)}%`
}
