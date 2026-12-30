import { useId, type ReactNode } from 'react'
import type { SettingDef } from './settings-registry'

/**
 * One row of the Settings page: the label and a one-line hint at the inline
 * start, the control at the end. Every row component draws itself through this frame, so
 * the page has one row shape. `hint` replaces the registry's hint where the row has a live
 * one (an update's state, the version); `hintLive` announces it as it changes.
 *
 * The label and the hint are the app's own words and take the page's direction, so a row mirrors
 * in right-to-left; a value inside a hint that someone else wrote (a path, a name) goes in a
 * `<bdi>`.
 *
 * `layout="block"` puts the control under the text at the row's full width, for a control
 * too wide for the row's end: a grid of theme cards, a list, a panel.
 */
export function SettingRow({
  setting,
  hint,
  hintLive = false,
  layout = 'inline',
  children
}: {
  setting: SettingDef
  hint?: ReactNode
  hintLive?: boolean
  layout?: 'inline' | 'block'
  children: ReactNode
}): React.JSX.Element {
  const id = useId()
  const labelId = `${id}-label`
  const hintId = `${id}-hint`
  return (
    <div
      role="group"
      aria-labelledby={labelId}
      aria-describedby={hintId}
      className="settings-page-row"
      data-layout={layout}
      data-testid={`settings-page-row-${setting.id}`}
    >
      <div className="settings-page-row-text">
        <div id={labelId} className="settings-page-row-label">
          {setting.label}
        </div>
        <p id={hintId} className="settings-page-row-hint" role={hintLive ? 'status' : undefined}>
          {hint ?? setting.hint}
        </p>
      </div>
      <div className="settings-page-row-control">{children}</div>
    </div>
  )
}
