import type { ReactNode } from 'react'
import { ExpandMoreIcon } from '../icons'

/**
 * The Workspace panel's row chrome (moved out of `Sidebar.tsx`): the foldable
 * section, the label row and the switch row. The settings controls the panel shares with the
 * Settings page (`settings-controls.tsx`) sit inside this chrome on the panel and inside the
 * page's `SettingRow` there, so each place keeps its own look and both write the same setting.
 *
 * Its look is `sidebar.css`'s (the settings panel's sheet, part of the window arrangement).
 * Nothing here calls `useDesign`: the design differences are that sheet's rules.
 */

export function SettingsSection({
  id,
  icon,
  title,
  summary,
  badge,
  expanded,
  onToggle,
  children
}: {
  id: string
  icon: ReactNode
  title: string
  /** Signal's header value, e.g. "Google · gemini-2.5-pro". */
  summary?: string
  /** Workbench's header badge, e.g. the model count. */
  badge?: ReactNode
  expanded: boolean
  onToggle: (id: string) => void
  children: ReactNode
}): React.JSX.Element {
  const bodyId = `settings-section-body-${id}`
  return (
    <section className="settings-section" data-open={expanded ? 'true' : 'false'}>
      <button
        type="button"
        className="settings-section-head kit-focus"
        aria-expanded={expanded}
        aria-controls={expanded ? bodyId : undefined}
        data-testid={`sidebar-section-${id}`}
        onClick={() => onToggle(id)}
      >
        <span className="settings-section-icon" aria-hidden="true">
          {icon}
        </span>
        <span className="settings-section-title">{title}</span>
        {badge !== undefined && badge !== null ? <span className="settings-section-badge">{badge}</span> : null}
        {summary !== undefined ? (
          <span className="settings-section-value" dir="auto">
            {summary}
          </span>
        ) : null}
        <ExpandMoreIcon size={16} className="settings-section-chev motion-disclosure" aria-hidden="true" />
      </button>
      {expanded ? (
        <div id={bodyId} className="settings-section-body motion-status-in" role="region" aria-label={title}>
          {children}
        </div>
      ) : null}
    </section>
  )
}

/** A label with an optional action at its inline end. */
export function LabelRow({ children, action }: { children: ReactNode; action?: ReactNode }): React.JSX.Element {
  return (
    <div className="settings-label-row">
      <span className="settings-label">{children}</span>
      {action}
    </div>
  )
}

/** A title and a one-line hint at the inline start, a control (usually a switch) at the end. */
export function SettingsSwitchRow({
  title,
  hint,
  children
}: {
  title: string
  hint: ReactNode
  children: ReactNode
}): React.JSX.Element {
  return (
    <div className="settings-switch-row">
      <div className="settings-switch-text">
        <div className="settings-switch-title">{title}</div>
        <div className="settings-hint">{hint}</div>
      </div>
      {children}
    </div>
  )
}
