import { useEffect, useRef } from 'react'
import { TRANSPARENT, setAlpha } from '../../theme/srgb'
import { REDUCED_MOTION_QUERY, prefersReducedMotion } from '../../theme/motion'

/**
 * `_DashboardBackgroundPainter` driven by
 * the screen's 18-second repeating `AnimationController`.
 *
 * A `CustomPaint` has no DOM equivalent, so this is the same arithmetic on a
 * `<canvas>`: one wash, four drifting cubic strokes and 24 particles. Flutter's
 * default `LinearGradient` runs centre-left to centre-right, which is why the wave
 * shader is horizontal.
 *
 * The original Home's painter in every design, at the original's strengths
 * (`BACKGROUND_TUNING`). Its colours are the active theme's resolved tokens instead of the
 * original's fixed navy (`#1C1B2E` / `#0F172A`), which darkened a light theme: the wash is
 * the theme's own surfaces, so text drawn over it stays on the colours it was designed for,
 * and the strokes and particles are its accent. Under reduced motion it paints one still
 * frame and no loop.
 */

/** How strongly each layer of the background paints (alpha, 0 to 1). */
export interface BackgroundTuning {
  /** The diagonal wash's three stops: page, app surface, inset surface. */
  readonly wash: readonly [number, number, number]
  /** The strokes' two gradient stops: accent, accent text. */
  readonly wave: readonly [number, number]
  readonly waveWidth: number
  readonly particles: number
}

/** The original painter's strengths (main: wash 0.2 / 0.62 / 0.48, strokes 0.2 / 0.12, particles 0.24). */
export const BACKGROUND_TUNING: BackgroundTuning = {
  wash: [0.2, 0.62, 0.48],
  wave: [0.2, 0.12],
  waveWidth: 1.2,
  particles: 0.24
}

const DURATION_MS = 18_000
const TAU = Math.PI * 2

export function DashboardBackground({
  primary,
  secondary,
  surface,
  washMid,
  washEnd
}: {
  /** The accent fill (`--accent`): the waves' first colour and the particles. */
  primary: string
  /** The accent as text (`--accent-text`) — the painter's parameter is named `secondary`. */
  secondary: string
  /** The page body (`--surface`): the base wash's first stop. */
  surface: string
  /** The app surface (`--surface-app`): the base wash's middle stop. */
  washMid: string
  /** The inset surface (`--surface-inset`): the base wash's last stop. */
  washEnd: string
}): React.JSX.Element {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)

  /**
   * The colours are read through a ref so the animation effect can have empty
   * deps. `AnimationController..repeat` is created once in `initState`
   * and keeps its phase for the app's lifetime — only `shouldRepaint`
   * fires on a colour change. Keying the rAF loop on the colours instead reset
   * `start` on every theme or accent switch, so the waves and particles jumped.
   */
  const colorsRef = useRef({ primary, secondary, surface, washMid, washEnd })
  colorsRef.current = { primary, secondary, surface, washMid, washEnd }

  /**
   * Under reduced motion the loop stops and one still frame is painted, so a colour
   * change has to ask for that frame again. Set by the animation effect.
   */
  const repaintStillRef = useRef<(() => void) | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (canvas === null) return
    const context = canvas.getContext('2d')
    if (context === null) return

    let frame = 0
    const start = performance.now()
    // motion.md §4.6: motion JavaScript drives checks for less motion before it
    // starts, and follows the setting if it changes while Home is open.
    let reduced = prefersReducedMotion()

    const paint = (now: number): void => {
      const { primary, secondary, surface, washMid, washEnd } = colorsRef.current
      const progress = reduced ? 0 : ((now - start) % DURATION_MS) / DURATION_MS
      const parent = canvas.parentElement
      const width = parent?.clientWidth ?? canvas.clientWidth
      const height = parent?.clientHeight ?? canvas.clientHeight
      const ratio = window.devicePixelRatio || 1

      if (width > 0 && height > 0) {
        if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio)
        if (canvas.height !== Math.round(height * ratio)) {
          canvas.height = Math.round(height * ratio)
        }
        context.setTransform(ratio, 0, 0, ratio, 0, 0)
        context.clearRect(0, 0, width, height)

        const base = context.createLinearGradient(0, 0, width, height)
        base.addColorStop(0, setAlpha(surface, BACKGROUND_TUNING.wash[0]))
        base.addColorStop(0.5, setAlpha(washMid, BACKGROUND_TUNING.wash[1]))
        base.addColorStop(1, setAlpha(washEnd, BACKGROUND_TUNING.wash[2]))
        context.fillStyle = base
        context.fillRect(0, 0, width, height)

        const wave = context.createLinearGradient(0, height / 2, width, height / 2)
        wave.addColorStop(0, TRANSPARENT)
        wave.addColorStop(1 / 3, setAlpha(primary, BACKGROUND_TUNING.wave[0]))
        wave.addColorStop(2 / 3, setAlpha(secondary, BACKGROUND_TUNING.wave[1]))
        wave.addColorStop(1, TRANSPARENT)
        context.strokeStyle = wave
        context.lineWidth = BACKGROUND_TUNING.waveWidth

        for (let i = 0; i < 4; i++) {
          const yBase = height * (0.18 + i * 0.18)
          const drift = Math.sin((progress + i * 0.19) * TAU) * 40
          context.beginPath()
          context.moveTo(-80, yBase + drift)
          context.bezierCurveTo(
            width * 0.25,
            yBase - 90 - drift,
            width * 0.62,
            yBase + 120 + drift,
            width + 80,
            yBase - drift
          )
          context.stroke()
        }

        context.fillStyle = setAlpha(primary, BACKGROUND_TUNING.particles)
        for (let i = 0; i < 24; i++) {
          const phase = (progress + i * 0.071) % 1
          const x = (width * ((i * 37) % 100)) / 100 + Math.sin((phase + i) * TAU) * 18
          const y = (height * phase + i * 29) % height
          context.beginPath()
          context.arc(x, y, 1.1 + (i % 3) * 0.45, 0, TAU)
          context.fill()
        }
      }

      frame = reduced ? 0 : requestAnimationFrame(paint)
    }

    const restart = (): void => {
      cancelAnimationFrame(frame)
      frame = requestAnimationFrame(paint)
    }
    repaintStillRef.current = () => {
      if (reduced) restart()
    }

    const query =
      typeof window.matchMedia === 'function' ? window.matchMedia(REDUCED_MOTION_QUERY) : null
    const onMotionChange = (event: MediaQueryListEvent): void => {
      reduced = event.matches
      restart()
    }
    query?.addEventListener('change', onMotionChange)

    // The still frame is sized to the page when it is painted; a resize asks for it again.
    // The running loop already re-reads the size every frame.
    const resizeObserver =
      typeof ResizeObserver === 'undefined'
        ? null
        : new ResizeObserver(() => {
            if (reduced) restart()
          })
    if (canvas.parentElement) resizeObserver?.observe(canvas.parentElement)

    frame = requestAnimationFrame(paint)
    return () => {
      cancelAnimationFrame(frame)
      query?.removeEventListener('change', onMotionChange)
      resizeObserver?.disconnect()
      repaintStillRef.current = null
    }
  }, [])

  useEffect(() => {
    repaintStillRef.current?.()
  }, [primary, secondary, surface, washMid, washEnd])

  return (
    <canvas
      ref={canvasRef}
      data-testid="home-background"
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 h-full w-full"
    />
  )
}
