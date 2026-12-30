import type { CSSProperties, ReactNode } from 'react'
import { typeChipColor } from '../prompts/type-colors'

/**
 * The kit's small read-only pieces: badge, keycap, spinner,
 * progress bar and the empty state, plus `MiniBadge` and `TypeChip`, which moved here from
 * prompts/SystemPromptBrowser.tsx (that module still re-exports them). Every look is in
 * components/ui/kit.css, one look in every design.
 */

export type BadgeTone = 'neutral' | 'accent' | 'magic' | 'success' | 'warning' | 'danger' | 'info'

export function Badge({
  children,
  tone = 'neutral',
  className = '',
  testId
}: {
  children: ReactNode
  tone?: BadgeTone
  className?: string
  testId?: string
}): React.JSX.Element {
  return (
    <span className={`kit-badge ${className}`} data-tone={tone} data-testid={testId}>
      {children}
    </span>
  )
}

/**
 * A keycap: `Ctrl`, `K`, `Enter`. A chord such as "Ctrl+K" is split into one cap per key,
 * unless `whole` keeps it as one cap whose text is the chord as written: the shortcuts sheet
 * does that, so "Ctrl+5" stays one readable, findable string.
 */
export function Kbd({
  children,
  className = '',
  whole = false
}: {
  children: ReactNode
  className?: string
  whole?: boolean
}): React.JSX.Element {
  if (!whole && typeof children === 'string' && children.includes('+') && children.length > 1) {
    const keys = children.split('+').filter((k) => k !== '')
    return (
      <span className={`kit-kbd-chord ${className}`}>
        {keys.map((key, i) => (
          <kbd key={`${key}-${i}`} className="kit-kbd">
            {key}
          </kbd>
        ))}
      </span>
    )
  }
  // A cap's text is key notation, read left to right in any layout: without this, a chord
  // that ends in a symbol ("Ctrl+/", "Ctrl+=") is drawn symbol-first in a right-to-left window.
  return (
    <kbd dir="ltr" className={`kit-kbd ${className}`}>
      {children}
    </kbd>
  )
}

/**
 * An indeterminate spinner: Signal's 14px ring, Workbench's turning arc. With a `label` it is
 * an indeterminate progress bar to assistive technology; without one it is decoration.
 */
export function Spinner({
  label,
  size = 14,
  className = '',
  testId
}: {
  label?: string
  size?: number
  className?: string
  testId?: string
}): React.JSX.Element {
  const style: CSSProperties = { width: size, height: size }
  return label !== undefined ? (
    <span
      role="progressbar"
      aria-label={label}
      className={`kit-spinner motion-spinner ${className}`}
      style={style}
      data-testid={testId}
    />
  ) : (
    <span aria-hidden="true" className={`kit-spinner motion-spinner ${className}`} style={style} data-testid={testId} />
  )
}

/** A determinate 6px bar. `value` is 0 – 1; anything outside is clamped. */
export function ProgressBar({
  value,
  label,
  className = '',
  testId
}: {
  value: number
  label: string
  className?: string
  testId?: string
}): React.JSX.Element {
  const clamped = Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0
  const percent = Math.round(clamped * 100)
  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={percent}
      className={`kit-progress ${className}`}
      data-testid={testId}
    >
      <div className="kit-progress-fill" style={{ width: `${clamped * 100}%` }} />
    </div>
  )
}

/**
 * A small pill for categories, capability tags and badges. `color` tints it with any colour
 * (a token, or a data colour); without one it takes the badge `tone`.
 */
export function MiniBadge({
  label,
  color,
  tone = 'neutral'
}: {
  label: string
  color?: string
  tone?: BadgeTone
}): React.JSX.Element {
  if (color === undefined) return <Badge tone={tone}>{label}</Badge>
  const style = { '--badge-tint': color } as CSSProperties
  return (
    <span className="kit-badge" data-tone="tint" style={style}>
      {label}
    </span>
  )
}

/**
 * The compact I/O type badge (T2I, I2V, …). The type's colour is data (prompts/type-colors.ts);
 * it tints the badge and marks it with a dot, while the text stays in the design's ink so it
 * reads at AA on every surface.
 */
export function TypeChip({ type }: { type: string }): React.JSX.Element {
  const style = { '--badge-tint': typeChipColor(type) } as CSSProperties
  return (
    <span className="kit-badge kit-type-chip" data-tone="type" style={style}>
      <span className="kit-type-dot" aria-hidden="true" />
      {type}
    </span>
  )
}

/** The empty state a screen or panel shows when it has nothing to list. */
export function EmptyState({
  icon,
  title,
  subtitle,
  hint
}: {
  icon: ReactNode
  title: string
  subtitle: string
  hint?: string
}): React.JSX.Element {
  return (
    <div className="kit-empty">
      <div className="kit-empty-icon" aria-hidden="true">
        {icon}
      </div>
      <h3 className="kit-empty-title">{title}</h3>
      <p className="kit-empty-subtitle">{subtitle}</p>
      {hint !== undefined ? <p className="kit-empty-hint">{hint}</p> : null}
    </div>
  )
}
