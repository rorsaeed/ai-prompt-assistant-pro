import { flushSync } from 'react-dom'
import { useConfigStore, type AppearancePatch } from '../stores/config'
import { prefersReducedMotion } from './motion'

/**
 * The `theme-change` motion (motion.md §1): a View Transition that reveals the
 * newly painted window as a circle growing out of the control that was pressed.
 *
 * The browser snapshots the window, runs the update, snapshots it again, and
 * `theme/motion.css` clips the new picture from nothing to the whole window. The page under
 * the two pictures is the live one throughout: nothing remounts, so unsent text and a
 * generation in flight carry on.
 *
 * It is motion JavaScript starts, so it checks the reduced-motion preference itself
 * (motion.md §4.6): the `::view-transition-*` pseudo-elements are not matched by the
 * stylesheet's one reduced-motion rule.
 */

/** `data-theme-transition` on `<html>` while a transition runs: which picture CSS plays. */
export type ThemeTransitionKind = 'reveal' | 'fade'

/**
 * How long the update may wait for the browser to call back. A window that is not being
 * painted (parked off-screen, occluded) never runs a View Transition's callback, and the
 * change must still land.
 */
export const THEME_TRANSITION_FALLBACK_MS = 300

/** The transition that owns `data-theme-transition`; a later one takes it over. */
let current = 0

function canAnimate(): boolean {
  return (
    typeof document !== 'undefined' &&
    'startViewTransition' in document &&
    document.visibilityState === 'visible' &&
    !prefersReducedMotion()
  )
}

/** The centre of `origin` in the viewport, or `null` when it has no box to grow from. */
function originPoint(origin: Element | null): { x: number; y: number } | null {
  if (origin === null || !origin.isConnected || origin === document.body) return null
  const rect = origin.getBoundingClientRect()
  if (rect.width === 0 && rect.height === 0) return null
  return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 }
}

/**
 * Runs `update` (which must repaint the page synchronously) inside a View Transition:
 * a circle growing from `origin`, or a cross-fade when there is no origin to grow from.
 * With no API, a hidden document or reduced motion it just runs `update`.
 *
 * Resolves once `update` has run; the pictures may still be animating.
 */
export function revealFrom(origin: Element | null, update: () => void): Promise<void> {
  if (!canAnimate()) {
    update()
    return Promise.resolve()
  }

  const root = document.documentElement
  const point = originPoint(origin)
  const kind: ThemeTransitionKind = point === null ? 'fade' : 'reveal'
  if (point !== null) {
    // The radius that reaches the farthest corner, so the easing spans the whole reveal.
    const radius = Math.hypot(
      Math.max(point.x, window.innerWidth - point.x),
      Math.max(point.y, window.innerHeight - point.y)
    )
    root.style.setProperty('--theme-reveal-x', `${point.x}px`)
    root.style.setProperty('--theme-reveal-y', `${point.y}px`)
    root.style.setProperty('--theme-reveal-r', `${radius}px`)
  }

  return new Promise<void>((resolve) => {
    current += 1
    const mine = current
    let ran = false
    const once = (): void => {
      if (ran) return
      ran = true
      update()
      resolve()
    }
    const release = (): void => {
      // A later transition has taken the attribute over; it clears it.
      if (mine === current) delete root.dataset['themeTransition']
    }

    root.dataset['themeTransition'] = kind
    const timer = window.setTimeout(once, THEME_TRANSITION_FALLBACK_MS)
    try {
      const transition = document.startViewTransition(once)
      // A skipped transition rejects `finished`; the update has run either way.
      transition.finished.then(release, release)
      transition.updateCallbackDone.then(
        () => window.clearTimeout(timer),
        () => window.clearTimeout(timer)
      )
    } catch {
      window.clearTimeout(timer)
      release()
      once()
    }
  })
}

/** The element the user is acting on, when a control does not hand its own over. */
function focusedElement(): Element | null {
  return typeof document === 'undefined' ? null : document.activeElement
}

/**
 * Changes the design, the mode or the theme with the `theme-change` motion.
 *
 * The new look is committed to the store at once, inside the transition, and main is told
 * afterwards (`patchOptimistic`): the swap must happen in the callback the browser
 * snapshots around, and the IPC reply and main's broadcast both arrive after it.
 * `flushSync` makes `ThemeProvider` repaint `<html>` before that callback returns.
 */
export function patchAppearance(patch: AppearancePatch, origin?: Element | null): Promise<void> {
  const from = origin === undefined ? focusedElement() : origin
  return useConfigStore
    .getState()
    .patchOptimistic(patch, (apply) => revealFrom(from, () => flushSync(apply)))
}
