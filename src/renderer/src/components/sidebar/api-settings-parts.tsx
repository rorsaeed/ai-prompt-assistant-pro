import type { CSSProperties, ReactNode } from 'react'
import { providerLabel } from '@shared/config'
import { RippleButton } from '../Ripple'
import { Badge, Switch, type BadgeTone } from '../ui/controls'
import { ExpandMoreIcon, InfoIcon } from '../icons'
import type { ProviderStatus } from './parts'

/**
 * Pieces API Settings' two groups share: the row a provider is,
 * and the parts of its open detail. Paint is sidebar.css, `.api-*`.
 */

const STATUS_BADGE: Record<ProviderStatus, { tone: BadgeTone; text: string }> = {
  saved: { tone: 'success', text: 'Key saved' },
  keyless: { tone: 'success', text: 'Ready' },
  local: { tone: 'success', text: 'Ready' },
  nokey: { tone: 'warning', text: 'No key' }
}

export function StatusBadge({ status }: { status: ProviderStatus }): React.JSX.Element {
  const badge = STATUS_BADGE[status]
  return (
    <Badge tone={badge.tone} className="api-row-badge">
      {badge.text}
    </Badge>
  )
}

/** An element id for a provider's form; provider names may hold spaces, ids may not. */
function detailId(provider: string): string {
  return `api-detail-${provider.replace(/[^A-Za-z0-9_-]/g, '-')}`
}

/** The brand colour as a custom property, so the stylesheet decides where it paints. */
function brandStyle(color: string): CSSProperties {
  return { '--brand': color } as CSSProperties
}

/**
 * One full-width row: the brand dot, the name and its badges, the subtitle, the status, and the
 * "visible in sidebar" switch. Pressing it opens `children` in place.
 */
export function ApiSettingsRow({
  provider,
  label = providerLabel(provider),
  color,
  subtitle,
  tags,
  badge,
  active,
  shown,
  onToggle,
  visible,
  onVisible,
  unavailable = null,
  struckWhenHidden = true,
  actions,
  children
}: {
  provider: string
  /** The name shown; a custom provider's edited display name. */
  label?: string
  color: string
  subtitle: string
  /** Badges beside the name, after "Active". */
  tags?: ReactNode
  /** The status badge at the row's end. */
  badge: ReactNode
  active: boolean
  shown: boolean
  onToggle: () => void
  visible: boolean
  onVisible: (next: boolean) => void
  /** Why the switch cannot be turned on, shown under the row; null when it can. */
  unavailable?: string | null
  /**
   * Whether a row switched off for the sidebar is struck through. A key provider is on until it
   * is hidden; a CLI engine is off until it is chosen, so its off state is the ordinary one.
   */
  struckWhenHidden?: boolean
  actions?: ReactNode
  children: ReactNode
}): React.JSX.Element {
  const reasonId = `${detailId(provider)}-unavailable`
  return (
    <div
      role="listitem"
      data-testid={`api-card-${provider}`}
      className="api-row"
      data-selected={shown ? 'true' : undefined}
      data-hidden={visible || !struckWhenHidden ? undefined : 'true'}
    >
      <div className="api-row-line">
        <RippleButton
          className="api-row-main kit-focus"
          aria-expanded={shown}
          aria-controls={shown ? detailId(provider) : undefined}
          aria-describedby={unavailable === null ? undefined : reasonId}
          onClick={onToggle}
        >
          <span className="api-brand-dot" style={brandStyle(color)} aria-hidden="true" />
          <span className="api-row-text">
            <span className="api-row-name">
              <span>{label}</span>
              {active ? <Badge tone="accent">Active</Badge> : null}
              {tags}
            </span>
            <span className="api-row-sub">{subtitle}</span>
          </span>
          {badge}
          <ExpandMoreIcon size={16} className="api-row-chev motion-disclosure" aria-hidden="true" />
        </RippleButton>
        <Switch
          label={visible ? `Hide ${label} from sidebar` : `Show ${label} in sidebar`}
          checked={visible}
          onChange={onVisible}
          // One that is on can always be turned off.
          disabled={unavailable !== null && !visible}
          describedBy={unavailable === null ? undefined : reasonId}
        />
        {actions}
      </div>
      {unavailable === null ? null : (
        <p className="api-row-unavailable" id={reasonId}>
          {unavailable}
        </p>
      )}
      {shown ? (
        <div className="api-detail" id={detailId(provider)}>
          {children}
        </div>
      ) : null}
    </div>
  )
}

/** The open row's head: the row already names the provider, so this adds its glyph and whole subtitle. */
export function ApiDetailHead({
  icon,
  color,
  children
}: {
  icon: ReactNode
  color: string
  children: ReactNode
}): React.JSX.Element {
  return (
    <div className="api-detail-head">
      <span className="api-brand-tile" style={brandStyle(color)} aria-hidden="true">
        {icon}
      </span>
      <p className="api-detail-sub">{children}</p>
    </div>
  )
}

export function Labelled({
  icon,
  label,
  children
}: {
  icon: ReactNode
  label: string
  children: ReactNode
}): React.JSX.Element {
  return (
    <label className="api-field">
      <FieldLabel icon={icon}>{label}</FieldLabel>
      {children}
    </label>
  )
}

/** A field's caption on its own, for a field that is a group rather than one control. */
export function FieldLabel({ icon, children }: { icon: ReactNode; children: ReactNode }): React.JSX.Element {
  return (
    <span className="api-label">
      <span className="api-label-icon" aria-hidden="true">
        {icon}
      </span>
      {children}
    </span>
  )
}

export function Note({ children }: { children: ReactNode }): React.JSX.Element {
  return (
    <div className="api-note">
      <InfoIcon size={14} aria-hidden="true" />
      <p>{children}</p>
    </div>
  )
}
