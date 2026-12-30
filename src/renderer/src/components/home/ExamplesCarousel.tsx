import { useCallback, useEffect, useRef, useState } from 'react'
import { scrollBehavior } from '../../theme/motion'
import { HOME_LAYOUT } from '../../theme/layout'
import { Button, IconButton } from '../ui/controls'
import {
  ChevronLeftIcon,
  ChevronRightIcon,
  CopyIcon,
  ImageIcon,
  ShuffleIcon
} from '../icons'
import { MiniIconButton, PreviewPane, SourcePill, hueStyle } from './parts'
import type { PromptExample } from './dashboard-data'

/**
 * `_CreativeExamplesCarousel` and `_PromptExampleCard`.
 *
 * The carousel is the one scrollable in the dashboard that opts mouse drag in,
 * via `_DesktopCarouselScrollBehavior` — the page's own
 * `SingleChildScrollView` does not, which is why pull-to-refresh is unreachable
 * with a mouse. Wheel input is translated to horizontal motion by
 * `_handlePointerSignal`: the larger of the two wheel axes wins and
 * the result is animated, not applied directly.
 *
 * The original's strip in every design: 314px glass cards in a 372px strip,
 * each with its own hue on the preview, the pill and the glow, and an arrow press moving
 * it 340px (`HOME_LAYOUT`). It snaps to a card, except while a drag moves it.
 *
 * Right to left: Chromium reports `scrollLeft` from 0 at the start down to
 * `-(scrollWidth - clientWidth)` at the end of a right-to-left scroller, so every target is
 * clamped to the range of the scroller's own direction (`carouselRange`). The arrows stay
 * physical — "left" shows what lies to the left — and a vertical wheel moves toward the
 * end of the list in either direction.
 */

/** The `scrollLeft` range of a scroller with `overflow` px to scroll, in its direction. */
export function carouselRange(overflow: number, rtl: boolean): [number, number] {
  const max = Math.max(overflow, 0)
  return rtl ? [-max, 0] : [0, max]
}

/** `offset` held to the scroller's range. */
export function clampCarousel(offset: number, overflow: number, rtl: boolean): number {
  const [low, high] = carouselRange(overflow, rtl)
  return Math.min(Math.max(offset, low), high)
}

/** The scroller's text direction, from its nearest `dir` or, failing that, its computed style. */
function isRtl(element: Element): boolean {
  const dir = element.closest('[dir]')?.getAttribute('dir')
  if (dir === 'rtl' || dir === 'ltr') return dir === 'rtl'
  return getComputedStyle(element).direction === 'rtl'
}

export function ExamplesCarousel({
  examples,
  onCopy,
  onUse,
  onShuffle
}: {
  examples: PromptExample[]
  onCopy: (example: PromptExample) => void
  onUse: (example: PromptExample) => void
  onShuffle: () => void
}): React.JSX.Element {
  const layout = HOME_LAYOUT
  const scrollRef = useRef<HTMLDivElement | null>(null)
  const dragState = useRef<{ pointerId: number; startX: number; startLeft: number } | null>(
    null
  )
  const [dragging, setDragging] = useState(false)
  const visibleExamples = examples.slice(0, 10)

  const scrollTo = useCallback((offset: number) => {
    const element = scrollRef.current
    if (element === null) return
    const next = clampCarousel(offset, element.scrollWidth - element.clientWidth, isRtl(element))
    if (next === element.scrollLeft) return
    element.scrollTo({ left: next, behavior: scrollBehavior() })
  }, [])

  /** `_nudge`: one step per press, clamped to the scroll extent. */
  const nudge = useCallback(
    (direction: -1 | 1) => {
      const element = scrollRef.current
      if (element === null) return
      scrollTo(element.scrollLeft + direction * layout.carouselStep)
    },
    [scrollTo, layout.carouselStep]
  )

  /**
   * `_handlePointerSignal`, which hands the event to
   * `pointerSignalResolver` — that *claims* the wheel tick, so exactly one
   * scrollable consumes it and the page behind never also scrolls.
   *
   * React registers `wheel` as a **passive** root listener, so
   * `event.preventDefault` on a synthetic wheel event is a no-op and
   * Chromium logs a warning. The native default therefore still ran alongside
   * the smooth scroll, moving the page and fighting the animation. Registering
   * directly with `{ passive: false }` is the only way to claim it.
   */
  useEffect(() => {
    const element = scrollRef.current
    if (element === null) return
    const handler = (event: WheelEvent): void => {
      // Ctrl + wheel sizes the interface; it is not a scroll, so it is left alone.
      if (event.ctrlKey) return
      const horizontal = Math.abs(event.deltaX) > Math.abs(event.deltaY)
      const delta = horizontal ? event.deltaX : event.deltaY
      if (delta === 0) return
      event.preventDefault()
      // A horizontal wheel is physical; a vertical one means "further along the list".
      const physical = horizontal || !isRtl(element) ? delta : -delta
      // A relative scroll, so a snapping strip snaps toward the wheel's direction —
      // the next card — instead of pulling a short notch back to the card it started on.
      element.scrollBy({ left: physical, behavior: scrollBehavior() })
    }
    element.addEventListener('wheel', handler, { passive: false })
    return () => element.removeEventListener('wheel', handler)
  }, [])

  // The mouse-drag half of `_DesktopCarouselScrollBehavior`. A drag is physical, so the
  // same arithmetic serves both directions.
  const onPointerDown = (event: React.PointerEvent<HTMLDivElement>): void => {
    const element = scrollRef.current
    if (element === null || event.button !== 0) return
    // Flutter holds a `Drag` until pointer-up wherever the pointer goes; capture
    // is the equivalent, and without it leaving the strip mid-drag silently
    // aborted the gesture.
    // Optional: not every environment implements pointer capture (jsdom does
    // not), and the drag still works without it — it just ends early if the
    // pointer leaves the strip.
    event.currentTarget.setPointerCapture?.(event.pointerId)
    dragState.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startLeft: element.scrollLeft
    }
  }

  const onPointerMove = (event: React.PointerEvent<HTMLDivElement>): void => {
    const state = dragState.current
    const element = scrollRef.current
    if (state === null || element === null || state.pointerId !== event.pointerId) return
    const dx = event.clientX - state.startX
    // Snapping is held off while a drag moves the strip, so it follows the pointer.
    if (!dragging && Math.abs(dx) > 2) setDragging(true)
    element.scrollLeft = state.startLeft - dx
  }

  const endDrag = (): void => {
    dragState.current = null
    setDragging(false)
  }

  return (
    <section className="home-examples" aria-labelledby="home-examples-title">
      <div className="home-section-head">
        <h2 id="home-examples-title" className="home-section-title">
          Creative Examples
        </h2>
        <span className="home-section-hint" dir="auto">
          From the prompts collection
        </span>
        <span className="home-spacer" />
        {/* The arrows scroll by physical left and right (icons.md §2), so they never mirror. */}
        <IconButton label="Scroll examples left" onClick={() => nudge(-1)}>
          <ChevronLeftIcon size={18} mirror={false} />
        </IconButton>
        <IconButton label="Scroll examples right" onClick={() => nudge(1)}>
          <ChevronRightIcon size={18} mirror={false} />
        </IconButton>
        <Button variant="outlined" onClick={onShuffle} data-testid="home-shuffle">
          <ShuffleIcon size={16} />
          Shuffle
        </Button>
      </div>
      <div
        ref={scrollRef}
        data-testid="home-examples-scroller"
        data-dragging={dragging ? 'true' : undefined}
        className="home-carousel"
        style={{ blockSize: layout.carouselHeight }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
      >
        {visibleExamples.map((example) => (
          <PromptExampleCard
            key={example.id}
            example={example}
            width={layout.exampleCardWidth}
            onCopy={() => onCopy(example)}
            onUse={() => onUse(example)}
          />
        ))}
      </div>
    </section>
  )
}

function PromptExampleCard({
  example,
  width,
  onCopy,
  onUse
}: {
  example: PromptExample
  width: number
  onCopy: () => void
  onUse: () => void
}): React.JSX.Element {
  return (
    <div
      className="home-card home-example"
      data-testid="home-example-card"
      style={{ ...hueStyle(example.accentColor), inlineSize: width }}
    >
      <div className="home-example-preview">
        <PreviewPane
          imageUrl={example.imageUrl}
          icon={<ImageIcon size={48} />}
        />
      </div>
      <div className="home-example-body">
        <SourcePill label={example.sourceLabel} hue={example.accentColor} />
        <span className="home-example-title" dir="auto">
          {example.title}
        </span>
        <p className="home-example-desc" dir="auto">
          {example.description ?? example.prompt}
        </p>
        <div className="home-example-actions">
          <MiniIconButton
            icon={<CopyIcon size={16} />}
            tooltip="Copy prompt"
            onClick={onCopy}
            testId="home-example-copy"
          />
          <span className="home-spacer" />
          <Button variant="tonal" size="sm" onClick={onUse} data-testid="home-example-use">
            Use
          </Button>
        </div>
      </div>
    </div>
  )
}
