

/**
 * How long an exit preset plays before its element should be removed (motion.md §4,
 * "Timers and listeners"), the same in every design.
 */
export const EXIT_REMOVE_MS = {
  toast: 200,
  attachment: 150,
  item: 180
} as const

export const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)'

/**
 * Whether the user asked the operating system for less motion. Motion that JavaScript
 * starts (smooth scrolling, `Element.animate`, a View Transition) checks this first
 * (motion.md §4.6); CSS motion is turned off in `theme/motion.css`.
 */
export function prefersReducedMotion(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia(REDUCED_MOTION_QUERY).matches
  )
}

/** The `behavior` for a scripted scroll: smooth, unless the user asked for less motion. */
export function scrollBehavior(): ScrollBehavior {
  return prefersReducedMotion() ? 'auto' : 'smooth'
}
