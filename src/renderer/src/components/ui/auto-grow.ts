import { useLayoutEffect, useState, type RefObject } from 'react'
import { COMPOSER_METRICS, FIELD_METRICS, lineHeightPx, type LineMetrics } from '../../theme/layout'

/**
 * The one auto-grow every multi-line field shares.
 *
 * A text area grows with its content between a minimum and a maximum height, then scrolls.
 * Both limits come from line metrics in theme/layout.ts, never from pixel constants in a
 * component, so a test can derive the expected heights. The kit field and the composers have
 * one set of metrics in every design.
 */

export type AutoGrowKind = 'field' | 'composer'

/** The line metrics each named kind grows on, the same in every design. */
export const GROW_METRICS: Readonly<Record<AutoGrowKind, LineMetrics>> = {
  field: FIELD_METRICS,
  composer: COMPOSER_METRICS
}

export interface AutoGrowOptions {
  /** Rows the content may occupy before it scrolls; replaces the table's maximum. */
  readonly maxRows?: number
  /** Rows the field always shows; replaces the table's minimum. */
  readonly minRows?: number
  /** `false` leaves the element alone (its CSS height and resize handle apply). */
  readonly enabled?: boolean
}

export interface AutoGrowLimits {
  /** Border-box heights, px. */
  readonly minPx: number
  readonly maxPx: number
}

/** The border-box height range for `metrics` in a viewport `viewportHeight` px tall. */
export function autoGrowLimits(
  metrics: LineMetrics,
  viewportHeight: number,
  options: AutoGrowOptions = {}
): AutoGrowLimits {
  const line = lineHeightPx(metrics)
  const chrome = metrics.paddingBlockPx + metrics.borderBlockPx
  const minContent = options.minRows !== undefined ? options.minRows * line : metrics.minContentPx
  const maxContent =
    options.maxRows !== undefined ? options.maxRows * line : metrics.maxContentPx(viewportHeight)
  const minPx = minContent + chrome
  return { minPx, maxPx: Math.max(minPx, maxContent + chrome) }
}

/**
 * The height for content that measures `scrollHeight` (padding included, as the DOM reports
 * it), and whether it must scroll.
 */
export function autoGrowHeight(
  scrollHeight: number,
  borderBlockPx: number,
  limits: AutoGrowLimits
): { heightPx: number; overflowY: 'hidden' | 'auto' } {
  const wanted = scrollHeight + borderBlockPx
  const heightPx = Math.min(limits.maxPx, Math.max(limits.minPx, wanted))
  return { heightPx, overflowY: wanted > limits.maxPx ? 'auto' : 'hidden' }
}

function currentViewportHeight(): number {
  return typeof window === 'undefined' ? 0 : window.innerHeight
}

/**
 * Sizes the text area in `ref` to its content whenever `value` or the viewport changes. Returns the limits in force, so a caller can lay out around them.
 *
 * `kind` names the kit field or the composer, or is a feature's own metrics (PromptFill's raw
 * editor, `PROMPT_FILL_LAYOUT.rawEditor`). Such metrics must be a module constant, not an
 * object built during render.
 */
export function useAutoGrow(
  ref: RefObject<HTMLTextAreaElement | null>,
  value: string,
  kind: AutoGrowKind | LineMetrics,
  options: AutoGrowOptions = {}
): AutoGrowLimits {
  const metrics = typeof kind === 'string' ? GROW_METRICS[kind] : kind
  const [viewportHeight, setViewportHeight] = useState(currentViewportHeight)
  const limits = autoGrowLimits(metrics, viewportHeight, options)
  const { minPx, maxPx } = limits

  // Only a maximum that depends on the viewport needs to hear about resizes.
  const followsViewport = options.enabled !== false && options.maxRows === undefined && kind === 'composer'
  useLayoutEffect(() => {
    if (!followsViewport) return
    const onResize = (): void => setViewportHeight(currentViewportHeight())
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [followsViewport])

  const enabled = options.enabled !== false
  useLayoutEffect(() => {
    const el = ref.current
    if (!el || !enabled) return
    // Collapse first, so the measurement reflects the content and the field can shrink.
    el.style.height = 'auto'
    const next = autoGrowHeight(el.scrollHeight, metrics.borderBlockPx, { minPx, maxPx })
    el.style.height = `${next.heightPx}px`
    el.style.overflowY = next.overflowY
  }, [ref, enabled, value, minPx, maxPx, metrics.borderBlockPx])

  return limits
}
