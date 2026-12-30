import {
  useRef,
  type ButtonHTMLAttributes,
  type CSSProperties,
  type InputHTMLAttributes,
  type KeyboardEvent,
  type ReactNode,
  type TextareaHTMLAttributes
} from 'react'
import { RippleButton } from '../Ripple'
import { CheckIcon, MagicIconScope } from '../icons'
import { chainHandlers, useTooltip } from './Tooltip'
import type { LineMetrics } from '../../theme/layout'
import { GROW_METRICS, useAutoGrow, type AutoGrowKind } from './auto-grow'

/**
 * The shared kit (the measurements): buttons, fields, chips
 * and the small controls, one component each, correct in both designs.
 *
 * Every look lives in components/ui/kit.css, keyed on the `data-variant` / `data-size`
 * attributes set here: one look in every design, so nothing below branches on
 * the design.
 * The kit sets no inline style of its own except the custom properties a control needs, and
 * merges a caller's `style` over them, so a caller adds to the kit's look instead of
 * replacing it. A kit button renders no native `title`: a caller's `title` (or
 * `tooltip`) becomes the kit's own tooltip, except on a disabled button (useButtonTooltip). The exports that existed before keep their names
 * and props; everything else is additive.
 */

export { Tooltip, useTooltip, chainHandlers, TOOLTIP_DELAY_MS } from './Tooltip'
export { Badge, Kbd, Spinner, ProgressBar, EmptyState, MiniBadge, TypeChip, type BadgeTone } from './feedback'
export { useAutoGrow, autoGrowLimits, autoGrowHeight, type AutoGrowKind } from './auto-grow'

export type ButtonVariant =
  | 'primary'
  | 'tonal'
  | 'outlined'
  | 'text'
  | 'danger'
  | 'danger-solid'
  | 'inverse'
  | 'magic'

export type ControlSize = 'sm' | 'md' | 'lg'

/** A caller's style over the kit's, so the caller adds to the kit instead of replacing it. */
export function mergeStyle(kit: CSSProperties | undefined, caller: CSSProperties | undefined): CSSProperties | undefined {
  if (kit === undefined) return caller
  if (caller === undefined) return kit
  return { ...kit, ...caller }
}

function joinIds(...ids: ReadonlyArray<string | undefined>): string | undefined {
  const joined = ids.filter((id): id is string => id !== undefined && id !== '').join(' ')
  return joined === '' ? undefined : joined
}

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant
  size?: ControlSize
  /** The hint shown on hover and keyboard focus. A `title` is taken as this. */
  tooltip?: ReactNode
  /** A shortcut the tooltip shows as keycaps, e.g. "Ctrl+Enter". */
  tooltipKbd?: string
}

/**
 * Wires the kit tooltip into a button's handlers: `hint` (from `tooltip` or `title`) becomes
 * the styled tooltip, and the native `title` is not rendered. The one exception is a disabled
 * button, which takes no focus and so could never open the kit tooltip: it keeps a text hint
 * as its native `title`, so the hint that says why it is disabled still shows on hover and
 * still describes it to a screen reader.
 */
export function useButtonTooltip(
  hint: ReactNode,
  kbd: string | undefined,
  describes: boolean,
  own: Pick<
    ButtonHTMLAttributes<HTMLButtonElement>,
    'onPointerEnter' | 'onPointerLeave' | 'onPointerDown' | 'onFocus' | 'onBlur' | 'aria-describedby' | 'disabled'
  >
): { handlers: Pick<ButtonHTMLAttributes<HTMLButtonElement>, 'onPointerEnter' | 'onPointerLeave' | 'onPointerDown' | 'onFocus' | 'onBlur' | 'aria-describedby' | 'title'>; tooltip: ReactNode } {
  const { triggerProps, tooltip } = useTooltip<HTMLButtonElement>(hint, { kbd, describes })
  return {
    handlers: {
      onPointerEnter: chainHandlers(own.onPointerEnter, triggerProps.onPointerEnter),
      onPointerLeave: chainHandlers(own.onPointerLeave, triggerProps.onPointerLeave),
      onPointerDown: chainHandlers(own.onPointerDown, triggerProps.onPointerDown),
      onFocus: chainHandlers(own.onFocus, triggerProps.onFocus),
      onBlur: chainHandlers(own.onBlur, triggerProps.onBlur),
      'aria-describedby': joinIds(own['aria-describedby'], triggerProps['aria-describedby']),
      title: own.disabled === true && typeof hint === 'string' && hint !== '' ? hint : undefined
    },
    tooltip
  }
}

/**
 * The kit button. `primary` is the filled emphasis, `tonal` Signal's tint or Workbench's
 * soft accent, `outlined`, `text` (ghost), `danger` the design's destructive treatment,
 * `danger-solid` a destructive confirm, `inverse` Stop, and `magic` the controls that rewrite
 * the user's prompt: Workbench's gradient glyph and magic text, Signal's accent emphasis.
 */
export function Button({
  variant = 'primary',
  size = 'md',
  tooltip,
  tooltipKbd,
  title,
  className = '',
  children,
  onPointerEnter,
  onPointerLeave,
  onPointerDown,
  onFocus,
  onBlur,
  'aria-describedby': describedBy,
  ...rest
}: ButtonProps): React.JSX.Element {
  const tip = useButtonTooltip(tooltip ?? title, tooltipKbd, true, {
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
        className={`kit-btn kit-focus ${className}`}
        data-variant={variant}
        data-size={size}
        {...tip.handlers}
        {...rest}
      >
        {variant === 'magic' ? <MagicIconScope>{children}</MagicIconScope> : children}
      </RippleButton>
      {tip.tooltip}
    </>
  )
}

type LegacyButtonProps = Omit<ButtonProps, 'variant'>

export function FilledButton(props: LegacyButtonProps): React.JSX.Element {
  return <Button {...props} variant="primary" />
}

export function TonalButton(props: LegacyButtonProps): React.JSX.Element {
  return <Button {...props} variant="tonal" />
}

export function OutlinedButton(props: LegacyButtonProps): React.JSX.Element {
  return <Button {...props} variant="outlined" />
}

export function TextButton(props: LegacyButtonProps): React.JSX.Element {
  return <Button {...props} variant="text" />
}

export function DangerButton(props: LegacyButtonProps): React.JSX.Element {
  return <Button {...props} variant="danger" />
}

/** A button for an action that rewrites the user's prompt (composer.md §4). */
export function MagicButton(props: LegacyButtonProps): React.JSX.Element {
  return <Button {...props} variant="magic" />
}

/**
 * An icon-only button. `label` is its accessible name and its tooltip. `tone="accent"` makes
 * its pressed state the accent's soft fill in Signal too (Workbench's pressed state always is).
 */
export function IconButton({
  children,
  label,
  size = 'md',
  tone = 'default',
  tooltip,
  tooltipKbd,
  title,
  className = '',
  onPointerEnter,
  onPointerLeave,
  onPointerDown,
  onFocus,
  onBlur,
  'aria-describedby': describedBy,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  label: string
  size?: Exclude<ControlSize, 'lg'>
  tone?: 'default' | 'accent'
  tooltip?: ReactNode
  tooltipKbd?: string
}): React.JSX.Element {
  const hint = tooltip ?? title ?? label
  const tip = useButtonTooltip(hint, tooltipKbd, hint !== label, {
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
        className={`kit-icon-btn kit-focus motion-press-icon ${className}`}
        data-size={size}
        data-tone={tone}
        {...tip.handlers}
        {...rest}
      >
        {children}
      </RippleButton>
      {tip.tooltip}
    </>
  )
}

/**
 * A single-line field. With `leading` (a glyph) it is wrapped so the glyph sits inside the
 * field at the inline start; otherwise it is the bare `<input>` it always was.
 */
export function TextField({
  className = '',
  leading,
  ...rest
}: InputHTMLAttributes<HTMLInputElement> & { leading?: ReactNode }): React.JSX.Element {
  if (leading === undefined) return <input className={`kit-field kit-focus-field ${className}`} {...rest} />
  return (
    <span className={`kit-field-wrap ${className}`}>
      <span className="kit-field-leading" aria-hidden="true">
        {leading}
      </span>
      <input className="kit-field kit-focus-field" data-leading="true" {...rest} />
    </span>
  )
}

/**
 * A multi-line field that grows with its content, between its minimum and `maxRows` lines, on
 * `FIELD_METRICS`, the same in every design (`useAutoGrow`). `autoGrow={false}`
 * leaves it at its CSS height with a vertical resize handle.
 */
export function TextArea({
  className = '',
  style,
  value,
  autoGrow = true,
  growKind = 'field',
  minRows,
  maxRows,
  ref: callerRef,
  ...rest
}: TextareaHTMLAttributes<HTMLTextAreaElement> & {
  value: string
  autoGrow?: boolean
  /** The kit field's or the composer's metrics, or a feature's own (a module constant) when its CSS draws another size. */
  growKind?: AutoGrowKind | LineMetrics
  minRows?: number
  maxRows?: number
  ref?: React.Ref<HTMLTextAreaElement>
}): React.JSX.Element {
  const ownRef = useRef<HTMLTextAreaElement | null>(null)
  const metrics = typeof growKind === 'string' ? GROW_METRICS[growKind] : growKind
  useAutoGrow(ownRef, value, growKind, { minRows, maxRows, enabled: autoGrow })
  const kitStyle: CSSProperties = { lineHeight: metrics.lineHeight }
  const setRef = (el: HTMLTextAreaElement | null): void => {
    ownRef.current = el
    if (typeof callerRef === 'function') callerRef(el)
    else if (callerRef) callerRef.current = el
  }
  return (
    <textarea
      ref={setRef}
      value={value}
      dir="auto"
      className={`kit-field kit-textarea kit-focus-field ${className}`}
      data-autogrow={autoGrow ? 'true' : undefined}
      style={mergeStyle(kitStyle, style)}
      {...rest}
    />
  )
}

/** `FilterChip`: one of several independent on/off filters (`role="checkbox"`). */
export function FilterChip({
  label,
  selected,
  onToggle,
  accent,
  testId,
  disabled = false
}: {
  label: ReactNode
  selected: boolean
  onToggle: (next: boolean) => void
  accent?: string
  testId?: string
  disabled?: boolean
}): React.JSX.Element {
  const style = accent !== undefined ? ({ '--chip-accent': accent } as CSSProperties) : undefined
  return (
    <RippleButton
      role="checkbox"
      aria-checked={selected}
      data-testid={testId}
      disabled={disabled}
      onClick={() => onToggle(!selected)}
      className="kit-chip kit-focus motion-press-chip motion-lift-chip"
      data-on={selected ? 'true' : undefined}
      data-accent={accent !== undefined ? 'true' : undefined}
      style={style}
    >
      {label}
    </RippleButton>
  )
}

/** A chip that fills in or runs a suggestion when pressed (the example prompts). */
export function SuggestionChip({
  label,
  onClick,
  disabled = false,
  leading,
  tooltip,
  testId
}: {
  label: ReactNode
  onClick: () => void
  disabled?: boolean
  leading?: ReactNode
  tooltip?: ReactNode
  testId?: string
}): React.JSX.Element {
  const tip = useButtonTooltip(tooltip, undefined, true, { disabled })
  return (
    <>
      <RippleButton
        data-testid={testId}
        disabled={disabled}
        onClick={onClick}
        className="kit-chip kit-chip-suggestion kit-focus motion-press-chip motion-lift-chip"
        {...tip.handlers}
      >
        {leading}
        <span className="kit-chip-text">{label}</span>
      </RippleButton>
      {tip.tooltip}
    </>
  )
}

/** Whether `el` lays out right to left: its nearest explicit `dir`, else its computed direction. */
function isRtl(el: HTMLElement): boolean {
  const host = el.closest('[dir="rtl"], [dir="ltr"]')
  if (host) return host.getAttribute('dir') === 'rtl'
  return getComputedStyle(el).direction === 'rtl'
}

export interface SegmentOption<T extends string> {
  value: T
  label: ReactNode
  /** The option's accessible name when its label is only a glyph. */
  ariaLabel?: string
  disabled?: boolean
  testId?: string
}

/**
 * A segmented control: a radio group drawn as a track of buttons. Arrow keys move the choice
 * (mirrored in RTL), Home and End jump to the ends, and only the chosen option is a tab stop.
 */
export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  label,
  size = 'md',
  testId,
  className = ''
}: {
  options: ReadonlyArray<SegmentOption<T>>
  value: T
  onChange: (next: T) => void
  label: string
  size?: Exclude<ControlSize, 'lg'>
  testId?: string
  className?: string
}): React.JSX.Element {
  const enabled = options.filter((o) => o.disabled !== true)
  const tabStop = enabled.some((o) => o.value === value) ? value : enabled[0]?.value

  const move = (event: KeyboardEvent<HTMLButtonElement>, from: T): void => {
    const rtl = isRtl(event.currentTarget)
    const index = enabled.findIndex((o) => o.value === from)
    let next: number | undefined
    switch (event.key) {
      case 'ArrowRight':
        next = index + (rtl ? -1 : 1)
        break
      case 'ArrowLeft':
        next = index + (rtl ? 1 : -1)
        break
      case 'ArrowDown':
        next = index + 1
        break
      case 'ArrowUp':
        next = index - 1
        break
      case 'Home':
        next = 0
        break
      case 'End':
        next = enabled.length - 1
        break
      default:
        return
    }
    event.preventDefault()
    const count = enabled.length
    if (count === 0) return
    const target = enabled[((next % count) + count) % count]
    if (!target) return
    const position = options.indexOf(target)
    const buttons = event.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role="radio"]')
    buttons?.item(position)?.focus()
    if (target.value !== value) onChange(target.value)
  }

  return (
    <div role="radiogroup" aria-label={label} className={`kit-segmented ${className}`} data-size={size} data-testid={testId}>
      {options.map((option) => {
        const checked = option.value === value
        return (
          <RippleButton
            key={option.value}
            role="radio"
            aria-checked={checked}
            aria-label={option.ariaLabel}
            tabIndex={option.value === tabStop ? 0 : -1}
            disabled={option.disabled}
            data-testid={option.testId}
            className="kit-segment kit-focus motion-press-chip"
            onClick={() => {
              if (!checked) onChange(option.value)
            }}
            onKeyDown={(event) => move(event, option.value)}
          >
            {option.label}
          </RippleButton>
        )
      })}
    </div>
  )
}

export function Switch({
  checked,
  onChange,
  label,
  disabled = false,
  busy,
  describedBy,
  testId
}: {
  checked: boolean
  onChange: (next: boolean) => void
  label: string
  disabled?: boolean
  /** What it changed is being done; it keeps the focus, which `disabled` would drop. The caller ignores a press. */
  busy?: boolean
  /** The id of the text that says more, such as why the switch is unavailable. */
  describedBy?: string
  testId?: string
}): React.JSX.Element {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      aria-describedby={describedBy}
      aria-busy={busy}
      data-testid={testId}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className="kit-switch kit-focus"
    >
      <span className="kit-switch-thumb motion-spring" />
    </button>
  )
}

export function Checkbox({
  checked,
  onChange,
  label,
  disabled = false,
  testId
}: {
  checked: boolean
  onChange: (next: boolean) => void
  label: ReactNode
  disabled?: boolean
  testId?: string
}): React.JSX.Element {
  return (
    <label className="kit-check-label" data-disabled={disabled ? 'true' : undefined}>
      <span className="kit-check-box">
        <input
          type="checkbox"
          checked={checked}
          disabled={disabled}
          data-testid={testId}
          onChange={(event) => onChange(event.target.checked)}
          className="kit-check kit-focus"
        />
        <CheckIcon size={12} strokeWidth={3} className="kit-check-tick" aria-hidden="true" />
      </span>
      <span className="kit-check-text">{label}</span>
    </label>
  )
}

/** A native radio: give a set the same `name` and the platform's arrow keys move between them. */
export function Radio({
  checked,
  onChange,
  label,
  name,
  value,
  disabled = false,
  testId
}: {
  checked: boolean
  onChange: (value: string) => void
  label: ReactNode
  name: string
  value: string
  disabled?: boolean
  testId?: string
}): React.JSX.Element {
  return (
    <label className="kit-check-label" data-disabled={disabled ? 'true' : undefined}>
      <input
        type="radio"
        name={name}
        value={value}
        checked={checked}
        disabled={disabled}
        data-testid={testId}
        onChange={(event) => {
          if (event.target.checked) onChange(value)
        }}
        className="kit-radio kit-focus"
      />
      <span className="kit-check-text">{label}</span>
    </label>
  )
}

/**
 * A native range: the platform's own arrow, Page and Home / End keys move it, and it mirrors in
 * RTL. Its thumb and filled track take the design's accent (Signal `--accent-text`, Workbench
 * `--accent`; kit.md §2, Slider). 
 */
export function Slider({
  className = '',
  ...rest
}: Omit<InputHTMLAttributes<HTMLInputElement>, 'type'>): React.JSX.Element {
  return <input type="range" className={`kit-range kit-focus ${className}`} {...rest} />
}

export function Divider({
  className = '',
  orientation = 'horizontal'
}: {
  className?: string
  orientation?: 'horizontal' | 'vertical'
}): React.JSX.Element {
  return (
    <div
      className={`kit-divider ${className}`}
      role="separator"
      aria-orientation={orientation}
      data-orientation={orientation}
    />
  )
}
