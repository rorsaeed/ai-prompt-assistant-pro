import { useLayoutEffect, useRef, type ReactNode } from 'react'
import { CheckCircleIcon, InfoIcon } from '../icons'
import { DialogTitle } from '../ui/Dialog'

/**
 * What a dialog that runs something long is made of: the Local Enhancer's two and the CLI engines'
 * installer. A head with a glyph tile, the facts read before it starts, the log
 * under its progress bar, and a pane for each way it ends. Paint is `local-enhancer.css` (`.lx-*`)
 * and `dialogs.css` (`.gd-*`), one version in every design.
 */

export function DialogHead({
  icon,
  tone = 'accent',
  title,
  subtitle,
  subtitleDir
}: {
  icon: ReactNode
  tone?: 'accent' | 'danger'
  title: string
  subtitle?: string
  /** For a name that may be in another language than the dialog's. */
  subtitleDir?: 'auto'
}): React.JSX.Element {
  return (
    <div className="gd-head">
      <span className="gd-tile lx-tile" data-tone={tone} aria-hidden="true">
        {icon}
      </span>
      <div className="gd-head-text">
        <DialogTitle>{title}</DialogTitle>
        {subtitle === undefined ? null : (
          <p className="gd-sub" dir={subtitleDir}>
            {subtitle}
          </p>
        )}
      </div>
    </div>
  )
}

export function InfoRow({
  tone,
  children
}: {
  tone: 'accent' | 'warning' | 'info' | 'danger'
  children: ReactNode
}): React.JSX.Element {
  return (
    <li className="lx-info" data-tone={tone}>
      <InfoIcon size={16} className="lx-info-glyph" aria-hidden="true" />
      <span>{children}</span>
    </li>
  )
}

/** The log of something running, pinned to its last line. */
export function Log({
  lines,
  height,
  testId
}: {
  lines: readonly string[]
  height: number
  testId: string
}): React.JSX.Element {
  const ref = useRef<HTMLDivElement | null>(null)

  // `addPostFrameCallback` + `animateTo(maxScrollExtent)` — pinned to the
  // bottom after every appended line.
  useLayoutEffect(() => {
    const node = ref.current
    if (node !== null) node.scrollTop = node.scrollHeight
  }, [lines])

  return (
    <div
      ref={ref}
      data-testid={testId}
      className="lx-log"
      role="log"
      aria-label="Progress log"
      aria-live="polite"
      tabIndex={0}
      dir="ltr"
      style={{ height }}
    >
      {lines.length === 0 ? (
        <p className="lx-log-empty">Starting…</p>
      ) : (
        lines.map((line, index) => <p key={`${index}-${line}`}>{line}</p>)
      )}
    </div>
  )
}

/** The progress console a dialog shows while it works: the bar over the log. */
export function LogPane({
  lines,
  progress,
  height,
  testId,
  label = 'Download progress'
}: {
  lines: readonly string[]
  /** How far it is, 0 to 100; null when that is not known. */
  progress: number | null
  height: number
  testId: string
  label?: string
}): React.JSX.Element {
  const percent = progress === null ? null : Math.round(Math.min(100, Math.max(0, progress)))

  return (
    <div className="lx-console">
      <div
        className="kit-progress lx-progress"
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        data-indeterminate={percent === null ? 'true' : undefined}
        {...(percent === null ? {} : { 'aria-valuenow': percent })}
      >
        <div
          className={`kit-progress-fill lx-progress-fill${percent === null ? ' motion-skeleton' : ''}`}
          style={{ width: percent === null ? '100%' : `${percent}%` }}
        />
      </div>
      <Log lines={lines} height={height} testId={testId} />
    </div>
  )
}

export function ErrorPane({ message }: { message: string }): React.JSX.Element {
  return (
    <div className="lx-error-pane" role="alert" dir="auto">
      {message}
    </div>
  )
}

export function DonePane({ title, body }: { title: string; body: string }): React.JSX.Element {
  return (
    <div className="lx-done" role="status">
      <span className="lx-done-disc motion-status-in" aria-hidden="true">
        <CheckCircleIcon size={36} />
      </span>
      <h2 className="lx-done-title">{title}</h2>
      <p className="lx-done-body">{body}</p>
    </div>
  )
}
