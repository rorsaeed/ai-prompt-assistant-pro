import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { IconButton } from '../ui/controls'

/**
 * The reusable parts of the dashboard: `_SourcePill`, `_MiniIconButton`
 * and `_PreviewPane`, drawn by home/home.css. `_GlassSurface`
 * is the `home-card` class, the original's glass in every design:
 * translucent over the canvas, with an edge and a glow in the item's hue that strengthen on
 * hover — CSS `:hover` instead of React state, so a hover never re-renders the card.
 */

/** A feature or source hue handed to home.css: the glyph, glow, edge and pill colour. */
export function hueStyle(hue: string | undefined): CSSProperties | undefined {
  return hue === undefined ? undefined : ({ '--home-hue': hue } as CSSProperties)
}

/**
 * `_SourcePill`: the category an example comes from, tinted in its hue (16% fill, 30%
 * edge). The original upper-cased the label for display only; home.css does the same, so
 * the text a screen reader or a search reads stays the category's own name.
 */
export function SourcePill({ label, hue }: { label: string; hue?: string }): React.JSX.Element {
  return (
    <span className="home-source" style={hueStyle(hue)}>
      {label}
    </span>
  )
}

/** `_MiniIconButton`: the kit's small icon button, named by its tooltip. */
export function MiniIconButton({
  icon,
  tooltip,
  onClick,
  testId
}: {
  icon: ReactNode
  tooltip: string
  onClick: () => void
  testId?: string
}): React.JSX.Element {
  return (
    <IconButton label={tooltip} size="sm" data-testid={testId} onClick={onClick}>
      {icon}
    </IconButton>
  )
}

/**
 * `_PreviewPane`. `Image.network` shows `fallback` from `loadingBuilder` while the bytes
 * are in flight and from `errorBuilder` when the request fails, so the tinted fallback is
 * visible in both states. The bottom scrim is a sibling in the `Stack` and is therefore
 * painted whenever a URL is present — including during loading — while a card with no URL
 * at all gets the bare fallback.
 */
export function PreviewPane({
  imageUrl,
  icon
}: {
  imageUrl: string | null
  icon: ReactNode
}): React.JSX.Element {
  const [loaded, setLoaded] = useState(false)

  useEffect(() => {
    setLoaded(false)
  }, [imageUrl])

  const fallback = (
    <div className="home-preview-fallback" data-testid="preview-fallback">
      {icon}
    </div>
  )

  if (imageUrl === null || imageUrl.length === 0) return fallback

  return (
    <>
      {loaded ? null : fallback}
      <img
        src={imageUrl}
        alt=""
        className="home-preview-image"
        style={{ opacity: loaded ? 1 : 0 }}
        onLoad={() => setLoaded(true)}
        onError={() => setLoaded(false)}
      />
      <div className="home-preview-scrim" />
    </>
  )
}

/**
 * Width of a live element, for the `LayoutBuilder` breakpoints.
 *
 * The measurement runs in a *layout* effect, not a passive one: `LayoutBuilder`
 * hands its builder the width during Flutter's layout phase, so a grid never
 * paints a frame at the wrong column count. A passive effect would commit the
 * zero-width first render to the screen and only then correct it, flashing the
 * 2-column fallback before snapping to 8. `useLayoutEffect` re-renders before
 * the browser paints, which is the same guarantee.
 */
export function useElementWidth<T extends HTMLElement>(): [
  React.RefObject<T | null>,
  number
] {
  const ref = useRef<T | null>(null)
  const [width, setWidth] = useState(0)

  useLayoutEffect(() => {
    const element = ref.current
    if (element === null) return
    setWidth(element.offsetWidth)
    // jsdom has no ResizeObserver; the initial measurement above is what the
    // component tests assert against.
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(() => setWidth(element.offsetWidth))
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  return [ref, width]
}
