import {
  useLayoutEffect,
  useRef,
  type ButtonHTMLAttributes,
  type ClipboardEventHandler,
  type KeyboardEventHandler,
  type ReactNode,
  type RefObject
} from 'react'
import { providerLabel } from '@shared/config'
import { useLocalEnhancerOwnNames } from '../../stores/local-enhancer-models'
import { COMPOSER_FRAME, COMPOSER_METRICS } from '../../theme/layout'
import { RippleButton } from '../Ripple'
import { useAutoGrow } from '../ui/auto-grow'
import { IconButton, useButtonTooltip } from '../ui/controls'
import { CloseIcon, ExpandMoreIcon, SendIcon, StopIcon, UploadFileIcon } from '../icons'

/**
 * The composer's parts. Chat assembles them today
 * (chat/ChatComposer.tsx); the Image, Video and SVG composers build on the same frame.
 *
 * Every part renders one tree, painted one way in every design: Signal's floating glass dock.
 * Only the tokens it is painted with differ between the designs, so switching
 * design restyles the composer without remounting it: the draft and a run in flight survive.
 * Sizes JavaScript needs (the editor's line metrics and padding, the thumbnail side, the
 * overlay clearance) come from the layout table.
 */

/** The frame's condition, which its border, ring and fill answer to. */
export type ComposerCardState = 'idle' | 'error' | 'nokey'

/**
 * The dock: centres the composer at the design's reading width and floats it over the
 * thread's bottom edge.
 */
export function ComposerDock({
  kind,
  testId,
  children
}: {
  kind: 'chat' | 'studio'
  testId?: string
  children: ReactNode
}): React.JSX.Element {
  const ref = useRef<HTMLDivElement | null>(null)
  useDockClearance(ref)
  return (
    <div ref={ref} className="composer-dock" data-kind={kind} data-testid={testId}>
      <div className="composer">{children}</div>
    </div>
  )
}

/**
 * The dock floats over the thread, so the scrolling content beside it (the dock's parent,
 * which the thread sits in) must keep the dock's height plus the clearance free under its
 * end. This writes that length to `--composer-clearance` on the parent and follows the dock
 * as it grows.
 */
export function useDockClearance(ref: RefObject<HTMLElement | null>): void {
  const clearance = COMPOSER_FRAME.overlayClearance
  useLayoutEffect(() => {
    const dock = ref.current
    const stage = dock?.parentElement ?? null
    if (dock === null || stage === null) return
    const write = (): void => {
      stage.style.setProperty('--composer-clearance', `${dock.offsetHeight + clearance}px`)
    }
    write()
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(write)
    observer?.observe(dock)
    return () => {
      observer?.disconnect()
      stage.style.removeProperty('--composer-clearance')
    }
  }, [ref, clearance])
}

/**
 * The frame itself, the glass dock. It lifts while files are dragged
 * over it, carries the generating edge during a run, and plays the design's error motion
 * once each time `flashKey` changes.
 */
export function ComposerCard({
  state,
  dropActive,
  generating,
  flashKey,
  testId,
  children
}: {
  state: ComposerCardState
  dropActive: boolean
  generating: boolean
  flashKey: number | null
  testId?: string
  children: ReactNode
}): React.JSX.Element {
  const ref = useRef<HTMLDivElement | null>(null)
  useLayoutEffect(() => {
    const el = ref.current
    if (el === null || flashKey === null) return
    // Re-adding the class restarts the animation (motion.ts, `motion-error`).
    el.classList.remove('motion-error')
    void el.offsetWidth
    el.classList.add('motion-error')
  }, [flashKey])
  return (
    <div
      ref={ref}
      className={`composer-card motion-drop-lift${generating ? ' motion-generating' : ''}`}
      data-state={state}
      data-drop-active={dropActive ? 'true' : undefined}
      data-testid={testId}
    >
      {children}
    </div>
  )
}

/**
 * The editor. It grows with its content on the layout table's line metrics and padding
 * (`composer` and `composerFrame.editorPadding`) up to their limit, then scrolls. The font
 * size and line height are set from the same metrics, so the painted lines and the arithmetic
 * agree in every design. Text the user typed takes its own direction (`dir="auto"`).
 */
export function ComposerEditor({
  editorRef,
  value,
  onChange,
  onKeyDown,
  onPaste,
  label,
  placeholder,
  readOnly = false,
  disabled = false,
  rewriting = false,
  testId
}: {
  editorRef: RefObject<HTMLTextAreaElement | null>
  value: string
  onChange: (value: string) => void
  onKeyDown?: KeyboardEventHandler<HTMLTextAreaElement>
  /** Files pasted into the editor. */
  onPaste?: ClipboardEventHandler<HTMLTextAreaElement>
  label: string
  placeholder: string
  readOnly?: boolean
  /** The editor takes no input at all (SVG Studio's field during a run, as it always has). */
  disabled?: boolean
  /** A helper is rewriting the text: the `rewrite` preset turns it to `--magic-text`. */
  rewriting?: boolean
  testId?: string
}): React.JSX.Element {
  useAutoGrow(editorRef, value, 'composer')
  const pad = COMPOSER_FRAME.editorPadding
  return (
    <textarea
      ref={editorRef}
      rows={1}
      dir="auto"
      className={`composer-editor${rewriting ? ' motion-rewrite' : ''}`}
      data-testid={testId}
      aria-label={label}
      placeholder={placeholder}
      value={value}
      readOnly={readOnly}
      disabled={disabled}
      onChange={(event) => onChange(event.target.value)}
      onKeyDown={onKeyDown}
      onPaste={onPaste}
      style={{
        fontSize: COMPOSER_METRICS.fontPx,
        lineHeight: COMPOSER_METRICS.lineHeight,
        paddingBlockStart: pad.blockStart,
        paddingBlockEnd: pad.blockEnd,
        paddingInline: pad.inline
      }}
    />
  )
}

/**
 * A line at the top of the frame. `busy` is a run
 * in flight, `danger` a failed send, `warning` a provider without its key, `note` a thing done that can be
 * undone. The snackbar
 * stays the announcement, so this line is not a live region.
 */
export function ComposerNotice({
  tone,
  glyph,
  children,
  actions,
  onDismiss,
  testId
}: {
  tone: 'busy' | 'danger' | 'warning' | 'note'
  glyph?: ReactNode
  children: ReactNode
  actions?: ReactNode
  onDismiss?: () => void
  testId?: string
}): React.JSX.Element {
  return (
    <div className="composer-notice motion-status-in" data-tone={tone} data-testid={testId}>
      {glyph !== undefined ? (
        <span className="composer-notice-glyph" aria-hidden="true">
          {glyph}
        </span>
      ) : null}
      <div className="composer-notice-text">{children}</div>
      {actions !== undefined || onDismiss !== undefined ? (
        <div className="composer-notice-actions">
          {actions}
          {onDismiss !== undefined ? (
            <IconButton size="sm" label="Dismiss" data-testid="composer-notice-dismiss" onClick={onDismiss}>
              <CloseIcon size={14} />
            </IconButton>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}

/** The three busy dots, bouncing in turn (`motion-dots`). */
export function ComposerDots(): React.JSX.Element {
  return (
    <span className="composer-dots motion-dots" aria-hidden="true">
      <span />
      <span />
      <span />
    </span>
  )
}

export interface ComposerToolProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  /** The accessible name, also the tooltip. */
  label: string
  /** The text beside the glyph. It hides when the frame is narrow; the name stays. */
  visibleLabel?: string
  glyph: ReactNode
  /** The magic role (composer.md §4): the glyph takes the design's magic gradient. */
  magic?: boolean
  /** The glyph is drawn in the accent (Prompt Director). */
  accentGlyph?: boolean
  /** A short tag after the label while the tool is on ("ON"). */
  tag?: string
  /** A round, glyph-only tool at every width (the +). */
  iconOnly?: boolean
  tooltipKbd?: string
  /**
   * A tooltip that says more than the name: it then describes the tool, and the name
   * stays `label`. Absent, the tooltip is the name, as before.
   */
  tooltip?: string
}

/**
 * A tool in the action bar: 32px, a glyph and an optional label that collapses to a named
 * icon button when the frame is narrow (composer.css `@container composer`). It can be a
 * menu's trigger: Base UI's render prop merges its ref and handlers in.
 */
export function ComposerTool({
  label,
  visibleLabel,
  glyph,
  magic = false,
  accentGlyph = false,
  tag,
  iconOnly = false,
  tooltipKbd,
  tooltip,
  className = '',
  onPointerEnter,
  onPointerLeave,
  onPointerDown,
  onFocus,
  onBlur,
  'aria-describedby': describedBy,
  ...rest
}: ComposerToolProps): React.JSX.Element {
  const tip = useButtonTooltip(tooltip ?? label, tooltipKbd, tooltip !== undefined, {
    onPointerEnter,
    onPointerLeave,
    onPointerDown,
    onFocus,
    onBlur,
    'aria-describedby': describedBy,
    disabled: rest.disabled
  })
  return (
    <>
      <RippleButton
        aria-label={label}
        className={`composer-tool kit-focus motion-press-tool ${className}`}
        data-magic={magic ? 'true' : undefined}
        data-accent-glyph={accentGlyph ? 'true' : undefined}
        data-icon-only={iconOnly ? 'true' : undefined}
        {...tip.handlers}
        {...rest}
      >
        {glyph}
        {visibleLabel !== undefined ? <span className="composer-tool-label">{visibleLabel}</span> : null}
        {tag !== undefined ? (
          <span className="composer-tool-tag" aria-hidden="true">
            {tag}
          </span>
        ) : null}
      </RippleButton>
      {tip.tooltip}
    </>
  )
}

/**
 * Send, and Stop in its place during a run (composer.md §2-§3). `muted` draws the disabled
 * look; `inert` additionally reports it (`aria-disabled`) for a press that does nothing.
 * Either way the press reaches `onClick`, which decides what happens, exactly as before.
 * With `text` it is the studios' labelled pill ("Generate" / "Stop"), and `glyph` replaces
 * the send glyph (Workbench's sparkles).
 */
export function ComposerSendButton({
  role,
  label,
  tooltip,
  tooltipKbd,
  muted = false,
  inert = false,
  text,
  glyph,
  onClick,
  testId
}: {
  role: 'send' | 'stop'
  label: string
  tooltip?: string
  tooltipKbd?: string
  muted?: boolean
  inert?: boolean
  text?: string
  glyph?: ReactNode
  onClick: () => void
  testId?: string
}): React.JSX.Element {
  const hint = tooltip ?? label
  const tip = useButtonTooltip(hint, tooltipKbd, hint !== label, {})
  return (
    <>
      <RippleButton
        aria-label={label}
        aria-disabled={inert ? true : undefined}
        className="composer-send kit-focus motion-press-send"
        data-role={role}
        data-muted={muted ? 'true' : undefined}
        data-wide={text !== undefined ? 'true' : undefined}
        data-testid={testId}
        onClick={onClick}
        {...tip.handlers}
      >
        {role === 'stop' ? (
          <>
            <span className="composer-send-orbit motion-orbit" aria-hidden="true" />
            <StopIcon size={16} />
          </>
        ) : (
          (glyph ?? <SendIcon size={18} />)
        )}
        {text !== undefined ? <span className="composer-send-text">{text}</span> : null}
      </RippleButton>
      {tip.tooltip}
    </>
  )
}

/**
 * The model pill (composer.md §2): the provider tile and the mono model name, then "+N" for
 * the other selected models. It opens the existing picker.
 */
export function ComposerModelPill({
  provider,
  models,
  warn,
  onClick,
  testId
}: {
  provider: string
  models: readonly string[]
  warn: boolean
  onClick: () => void
  testId?: string
}): React.JSX.Element {
  // One of the user's own files by its display name, never its opaque id.
  const ownNames = useLocalEnhancerOwnNames()
  const first = models[0] === undefined ? undefined : ownNames(models[0])
  const extra = models.length - 1
  const name = providerLabel(provider)
  const tip = useButtonTooltip(
    first === undefined ? `${name}: no model selected` : `${name}: ${models.map(ownNames).join(', ')}`,
    undefined,
    true,
    {}
  )
  return (
    <>
      <RippleButton
        className="composer-model kit-focus motion-press-chip"
        aria-haspopup="dialog"
        data-warn={warn ? 'true' : undefined}
        data-testid={testId}
        onClick={onClick}
        {...tip.handlers}
      >
        <span className="composer-model-tile" aria-hidden="true">
          {name.charAt(0).toUpperCase()}
        </span>
        <span className="sr-only">Model: </span>
        <span className="composer-model-name">{first ?? 'No model'}</span>
        {extra > 0 ? <span className="composer-model-more">+{extra}</span> : null}
        <ExpandMoreIcon size={14} className="composer-model-chevron" aria-hidden="true" />
      </RippleButton>
      {tip.tooltip}
    </>
  )
}

/**
 * The attachment tray at the top of the frame: thumbnails, a dashed tile that adds more, and
 * an action column (Analyze).
 */
export function ComposerTray({
  testId,
  children,
  addTile,
  actions
}: {
  testId?: string
  children: ReactNode
  addTile?: ReactNode
  actions?: ReactNode
}): React.JSX.Element {
  return (
    <div className="composer-tray" data-testid={testId}>
      <div className="composer-tray-items">
        {children}
        {addTile}
      </div>
      {actions !== undefined ? <div className="composer-tray-actions">{actions}</div> : null}
    </div>
  )
}

/**
 * The frame as a drop target while files are dragged over the page: a dashed veil over the
 * whole dock. The drop itself is still
 * routed by the shell (page-drop.ts).
 */
export function ComposerDropLayer({
  title,
  detail,
  testId
}: {
  title: string
  detail: string
  testId?: string
}): React.JSX.Element {
  return (
    <div className="composer-drop motion-scrim-in" role="status" data-testid={testId}>
      <div className="composer-drop-zone">
        <span className="composer-drop-glyph motion-drop-icon" aria-hidden="true">
          <UploadFileIcon size={24} />
        </span>
        <span className="flex flex-col">
          <span className="composer-drop-title">{title}</span>
          <span className="composer-drop-sub">{detail}</span>
        </span>
      </div>
    </div>
  )
}

/** The hint row under the frame. */
export function ComposerFooter({ children }: { children: ReactNode }): React.JSX.Element {
  return <div className="composer-footer">{children}</div>
}
