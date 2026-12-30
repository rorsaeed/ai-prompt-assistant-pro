import { useEffect, useId, useRef, useState } from 'react'
import type { StartupTab } from '@shared/config'
import type { LoginItemStatus } from '@shared/ipc'
import { useConfigStore } from '../../../stores/config'
import { SegmentedControl, Switch } from '../../ui/controls'

import { SettingRow } from '../SettingRow'
import type { SettingRowProps } from '../settings-registry'

/**
 * The General & startup section's rows: the first tab, "Start with Windows" and the window's
 * remembered place.
 */

const STARTUP_TAB_LABELS: Record<StartupTab, string> = { home: 'Home', last: 'Last used' }

/** `startup_tab`: Home, as always, or the tab used last (`last_tab_route`). */
export function StartupTabSetting({ setting }: SettingRowProps): React.JSX.Element {
  const startupTab = useConfigStore((s) => s.config?.startup_tab ?? 'home')
  const patch = useConfigStore((s) => s.patch)
  return (
    <SettingRow setting={setting}>
      <SegmentedControl<StartupTab>
        label={setting.label}
        size="sm"
        testId="settings-page-startup-tab"
        value={startupTab}
        onChange={(value) => void patch({ startup_tab: value })}
        options={(['home', 'last'] as const).map((value) => ({
          value,
          label: STARTUP_TAB_LABELS[value],
          testId: `settings-page-startup-tab-${value}`
        }))}
      />
    </SettingRow>
  )
}

/** `window_restore_bounds`: off maximizes the window at launch, as it always did. */
export function WindowRestoreSetting({ setting }: SettingRowProps): React.JSX.Element {
  const restore = useConfigStore((s) => s.config?.window_restore_bounds ?? false)
  const patch = useConfigStore((s) => s.patch)
  return (
    <SettingRow setting={setting}>
      <Switch
        label={setting.label}
        testId="settings-page-window-restore"
        checked={restore}
        onChange={(next) => void patch({ window_restore_bounds: next })}
      />
    </SettingRow>
  )
}

type LoginItemView =
  | { readonly phase: 'loading' }
  | { readonly phase: 'ready'; readonly status: LoginItemStatus }
  | { readonly phase: 'error' }

/**
 * "Start with Windows": the operating system's login item, which MAIN reads and sets. Offered
 * only in the installed app; anywhere else the switch is disabled and the hint says why.
 */
export function StartWithWindowsSetting({ setting }: SettingRowProps): React.JSX.Element {
  const [view, setView] = useState<LoginItemView>({ phase: 'loading' })
  const [busy, setBusy] = useState(false)
  const reasonId = useId()
  // The round trip can land after the page has gone.
  const mounted = useRef(true)
  useEffect(() => {
    mounted.current = true
    void window.api.app.loginItem().then(
      (status) => {
        if (mounted.current) setView({ phase: 'ready', status })
      },
      () => {
        if (mounted.current) setView({ phase: 'error' })
      }
    )
    return () => {
      mounted.current = false
    }
  }, [])

  const status = view.phase === 'ready' ? view.status : null
  const hint =
    view.phase === 'loading'
      ? 'Checking Windows…'
      : view.phase === 'error'
        ? "Could not read Windows' startup list"
        : view.status.available
          ? setting.hint
          : (view.status.reason ?? 'Available in the installed app')

  const toggle = (next: boolean): void => {
    setBusy(true)
    void window.api.app.setLoginItem(next).then(
      (result) => {
        if (!mounted.current) return
        setBusy(false)
        setView({ phase: 'ready', status: result })
      },
      () => {
        if (!mounted.current) return
        setBusy(false)
        setView({ phase: 'error' })
      }
    )
  }

  return (
    <SettingRow setting={setting} hintLive hint={<span id={reasonId}>{hint}</span>}>
      <Switch
        label={setting.label}
        testId="settings-page-start-with-windows"
        checked={status?.enabled ?? false}
        disabled={busy || status === null || !status.available}
        describedBy={reasonId}
        onChange={toggle}
      />
    </SettingRow>
  )
}
