import { Fragment, useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import type { LocalEnhancerCatalogModel } from '@shared/local-enhancer-models'
import { ChevronRightIcon } from '../icons'
import { RippleButton } from '../Ripple'
import {
  LOCAL_ENHANCER_HERE_LABEL,
  localModelAwayLabel,
  localModelFoldLabel,
  localModelRuns,
  localModelsArriving,
  type LocalModelKnowledge,
  type LocalModelRow
} from './local-enhancer-model-list'

/**
 * Built-in AI · Text's models in a picker's list or the Workspace panel: *On this computer*
 * first, then *To download*, where the chosen ones and what is under way are always shown and the rest is one line that
 * opens. It opens by itself for a search, with nothing on this computer, and when the picker was opened to find a model
 * (`startOpen`). Whether it is open is not kept. Until something says what is here, the rows are one plain list.
 *
 * A tick never moves a row under the pointer or the keyboard: while the focus is in the list, its rows stay where they
 * were when it came, and a tick shows on the row itself. They are placed again when the focus leaves (after the click
 * that took it, or the button being pressed would move from under it), or when the fold is pressed. A row that moves all
 * the same (its download ended) keeps the focus it had.
 */
export function LocalModelRuns<T extends { readonly id: string }>({
  rows,
  catalog,
  known,
  chosen,
  arrange,
  searching,
  startOpen = false,
  testId,
  children
}: {
  rows: readonly T[]
  catalog: readonly LocalEnhancerCatalogModel[]
  known: LocalModelKnowledge
  /** The models chosen now: never folded away. */
  chosen: readonly string[]
  /** The place's own order of the rows, by what is chosen (the panel's: the chosen ones first). */
  arrange?: (rows: readonly T[], chosen: readonly string[]) => readonly T[]
  /** A search is typed: what it found is shown, folded or not. */
  searching: boolean
  startOpen?: boolean
  /** The place's prefix: each heading is `<testId>-group`. */
  testId: string
  children: (item: LocalModelRow<T>) => ReactNode
}): React.JSX.Element {
  const [open, setOpen] = useState(startOpen)
  // The choice the rows are placed by while the focus is among them; null: the live one.
  const [held, setHeld] = useState<readonly string[] | null>(null)
  const root = useRef<HTMLDivElement>(null)
  const focused = useRef<HTMLElement | null>(null)
  const pressed = usePointerPressed()
  const release = useRef<(() => void) | null>(null)
  useEffect(() => () => release.current?.(), [])
  // The fold was just opened: what it held comes into view, which would else be under the list's edge.
  const unfolded = useRef(false)
  // The press that opened it may be the first of a double-click, whose second would land on a row scrolled under it.
  const justUnfolded = useRef(false)
  const hereId = useId()
  const awayId = useId()
  const foldedId = useId()

  useLayoutEffect(() => {
    const was = focused.current
    if (was === null || was.isConnected || root.current === null) return
    focused.current = null
    // Taken by something else meanwhile (a dialog that opened): it stays there.
    const now = document.activeElement
    if (now !== null && now !== document.body && !now.contains(root.current)) return
    const buttons = [...root.current.querySelectorAll<HTMLElement>('[data-testid]')]
    const again = buttons.find((button) => button.dataset['testid'] === was.dataset['testid'])
    ;(again ?? buttons.find((button) => button.dataset['testid'] === `${testId}-fold`))?.focus({ preventScroll: true })
  })

  useLayoutEffect(() => {
    if (!unfolded.current) return
    unfolded.current = false
    const scroller = root.current?.parentElement
    const fold = root.current?.querySelector(`[data-testid="${testId}-fold"]`)
    if (scroller === null || scroller === undefined || fold === null || fold === undefined) return
    // Its own scroll alone: `scrollIntoView` would move whatever holds it too.
    scroller.scrollTop += fold.getBoundingClientRect().top - scroller.getBoundingClientRect().top
  }, [open, testId])

  const letGo = (): void => {
    release.current = null
    // The focus came back meanwhile: its rows stay.
    if (root.current?.contains(document.activeElement) === true) return
    setHeld(null)
  }

  const draw = (item: LocalModelRow<T>): React.JSX.Element => <Fragment key={item.row.id}>{children(item)}</Fragment>
  const place = (content: ReactNode): React.JSX.Element => (
    <div
      ref={root}
      className="settings-model-runs"
      onClickCapture={(event) => {
        if (event.detail <= 1) justUnfolded.current = false
        else if (justUnfolded.current && !(event.target as Element).closest('.settings-model-fold')) event.stopPropagation()
      }}
      onFocus={(event) => {
        focused.current = event.target
        if (held === null) setHeld(chosen)
      }}
      onBlur={(event) => {
        // Going to nothing with the window's own focus lost, it comes back to the same row.
        const to = event.relatedTarget
        if (to === null ? !document.hasFocus() : event.currentTarget.contains(to)) return
        focused.current = null
        release.current?.()
        if (pressed.current) release.current = afterThePress(letGo)
        else setHeld(null)
      }}
    >
      {content}
    </div>
  )

  const by = held ?? chosen
  // With the fold closed a model chosen from elsewhere meanwhile is still shown.
  const stays = held === null || open ? by : [...held, ...chosen]
  const runs = localModelRuns(rows, catalog, known, stays, arrange === undefined ? undefined : (given) => arrange(given, by))
  if (runs === null) return place(rows.map((row) => draw({ row, state: null })))

  const { here, others, shown, folded, allRead } = runs
  const arriving = searching ? [] : localModelsArriving(known.view)
  const none = here.length === 0 && !searching
  const all = searching || none
  const away = all ? others : shown
  const title = (id: string, label: string, count: number): React.JSX.Element => (
    <div className="settings-eyebrow settings-model-run-title" id={id} data-testid={`${testId}-group`}>
      {label}
      <span className="settings-model-run-count">{count}</span>
    </div>
  )

  return place(
    <>
      {here.length > 0 ? (
        <div className="settings-model-run" role="group" aria-labelledby={hereId} data-run="here">
          {title(hereId, LOCAL_ENHANCER_HERE_LABEL, here.length)}
          {here.map(draw)}
        </div>
      ) : null}
      {arriving.map((model) => (
        <p key={model.id} className="settings-model-run-empty" data-testid={`${testId}-arriving`}>
          <bdi>{model.name}</bdi> from Hugging Face: {model.line}.
        </p>
      ))}
      {none && allRead && arriving.length === 0 ? (
        <p className="settings-model-run-empty" data-testid={`${testId}-none-here`}>
          No model is on this computer yet. Open Manage models… to download one.
        </p>
      ) : null}
      {away.length > 0 ? (
        <div className="settings-model-run" role="group" aria-labelledby={awayId} data-run="away">
          {title(awayId, localModelAwayLabel(away), away.length)}
          {away.map(draw)}
        </div>
      ) : null}
      {!all && folded.length > 0 ? (
        <>
          <RippleButton
            className="settings-model-fold kit-focus"
            aria-expanded={open}
            aria-controls={open ? foldedId : undefined}
            data-testid={`${testId}-fold`}
            onClick={() => {
              unfolded.current = !open
              justUnfolded.current = !open
              setOpen(!open)
              setHeld(chosen)
            }}
          >
            <span className="settings-model-fold-caret" aria-hidden="true">
              <ChevronRightIcon size={14} />
            </span>
            {localModelFoldLabel(folded)}
          </RippleButton>
          {open ? (
            <div className="settings-model-run" role="group" id={foldedId} aria-label={localModelAwayLabel(folded)} data-run="folded">
              {folded.map(draw)}
            </div>
          ) : null}
        </>
      ) : null}
    </>
  )
}

const PRESSED = ['pointerdown', 'mousedown'] as const
const LET_GO = ['pointerup', 'pointercancel', 'mouseup'] as const

/**
 * Whether a pointer is held down anywhere in the window. A touch has let go before the focus moves: its tap is then sent
 * as a mouse's press, release and click, so the mouse's own events count too.
 */
function usePointerPressed(): React.RefObject<boolean> {
  const pressed = useRef(false)
  useEffect(() => {
    const down = (): void => {
      pressed.current = true
    }
    const up = (): void => {
      pressed.current = false
    }
    for (const name of PRESSED) document.addEventListener(name, down, true)
    for (const name of LET_GO) document.addEventListener(name, up, true)
    return () => {
      for (const name of PRESSED) document.removeEventListener(name, down, true)
      for (const name of LET_GO) document.removeEventListener(name, up, true)
    }
  }, [])
  return pressed
}

/** Runs `then` once the pointer held down now was let go and its click delivered; answers what calls that off. */
function afterThePress(then: () => void): () => void {
  let timer: number | null = null
  const ended = (): void => {
    stop()
    // The click comes right after the release: a task later it has been heard.
    timer = window.setTimeout(then, 0)
  }
  const stop = (): void => {
    for (const name of LET_GO) document.removeEventListener(name, ended, true)
  }
  for (const name of LET_GO) document.addEventListener(name, ended, true)
  return () => {
    stop()
    if (timer !== null) window.clearTimeout(timer)
  }
}
