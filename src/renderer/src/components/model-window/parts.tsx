import { useLayoutEffect, useRef, useState, type RefObject } from 'react'
import { MODEL_WINDOW_LAYOUT } from '../../theme/layout'
import { markedParts } from './model-window'

/** The model window's small parts. */

export function Marked({ text, query }: { text: string; query: string }): React.JSX.Element {
  const parts = markedParts(text, query)
  return (
    <>
      {parts.map((part, at) =>
        part.marked ? (
          <mark key={at} className="slib-mark">
            {part.text}
          </mark>
        ) : (
          <span key={at}>{part.text}</span>
        )
      )}
    </>
  )
}

export interface WindowTab<T extends string> {
  readonly id: T
  readonly label: string
  readonly icon: (props: { size?: number }) => React.JSX.Element
  readonly testId: string
  /** How many downloads run or wait, said on the tab that lists them. */
  readonly downloads?: number
  readonly downloadsTestId?: string
}

/** The tabs in a model window's head: ← → go from one to the next. */
export function WindowTabs<T extends string>({
  label,
  tabs,
  shown,
  onShow,
  tabId,
  panelId
}: {
  label: string
  tabs: readonly WindowTab<T>[]
  shown: T
  onShow: (id: T) => void
  tabId: (id: T) => string
  panelId: (id: T) => string
}): React.JSX.Element {
  const buttons = useRef(new Map<string, HTMLButtonElement>())
  return (
    <div className="slib-tabs" role="tablist" aria-label={label}>
      {tabs.map(({ id, label: name, icon: Icon, testId, downloads = 0, downloadsTestId }, at) => {
        const selected = id === shown
        return (
          <button
            key={id}
            ref={(element) => {
              if (element === null) buttons.current.delete(id)
              else buttons.current.set(id, element)
            }}
            type="button"
            role="tab"
            id={tabId(id)}
            aria-selected={selected}
            aria-controls={selected ? panelId(id) : undefined}
            aria-label={downloads > 0 ? `${name}, ${downloads} ${downloads === 1 ? 'download' : 'downloads'}` : undefined}
            tabIndex={selected ? 0 : -1}
            className="slib-tab kit-focus"
            data-testid={testId}
            onClick={() => onShow(id)}
            onKeyDown={(event) => {
              const step = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0
              if (step === 0) return
              event.preventDefault()
              const next = tabs[(at + step + tabs.length) % tabs.length]
              if (next === undefined) return
              onShow(next.id)
              buttons.current.get(next.id)?.focus()
            }}
          >
            <Icon size={14} />
            {name}
            {downloads > 0 ? (
              <span className="slib-filters-badge" aria-hidden="true" data-testid={downloadsTestId}>
                {downloads}
              </span>
            ) : null}
          </button>
        )
      })}
    </div>
  )
}

/**
 * Whether a model window is wide enough for its filters' column (`filtersFoldBelow` of its own width),
 * measured on the window itself with a ResizeObserver, never the app's window. jsdom lays nothing out and reports 0:
 * an unmeasured window keeps the column.
 */
export function useWideLibrary(ref: RefObject<HTMLDivElement | null>): boolean {
  const [width, setWidth] = useState<number | null>(null)
  useLayoutEffect(() => {
    const element = ref.current
    if (element === null) return
    setWidth(element.getBoundingClientRect().width)
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver((entries) => {
      const entry = entries[entries.length - 1]
      if (entry !== undefined) setWidth(entry.contentRect.width)
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [ref])
  return width === null || width === 0 || width >= MODEL_WINDOW_LAYOUT.filtersFoldBelow
}
