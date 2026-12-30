import { useEffect, useRef, useState } from 'react'
import { useConfigStore } from '../../../stores/config'
import { Button, Switch } from '../../ui/controls'
import { showSnackbar } from '../../ui/Snackbar'
import { SettingRow } from '../SettingRow'
import type { SettingRowProps } from '../settings-registry'

/**
 * The Notifications section's rows. MAIN shows the notification, reads both keys
 * at the moment work finishes, and decides whether the window is in the background; these rows
 * only write the keys and ask MAIN for a test.
 */

/** `notify_when_done`: off shows nothing, as always. */
export function NotifyWhenDoneSetting({ setting }: SettingRowProps): React.JSX.Element {
  const enabled = useConfigStore((s) => s.config?.notify_when_done ?? false)
  const patch = useConfigStore((s) => s.patch)
  return (
    <SettingRow setting={setting}>
      <Switch
        label={setting.label}
        testId="settings-page-notify-when-done"
        checked={enabled}
        onChange={(next) => void patch({ notify_when_done: next })}
      />
    </SettingRow>
  )
}

/** `notify_sound`: the notification's sound. Offered only while notifications are on. */
export function NotifySoundSetting({ setting }: SettingRowProps): React.JSX.Element {
  const enabled = useConfigStore((s) => s.config?.notify_when_done ?? false)
  const sound = useConfigStore((s) => s.config?.notify_sound ?? false)
  const patch = useConfigStore((s) => s.patch)
  return (
    <SettingRow setting={setting} hint={enabled ? setting.hint : 'Turn on notifications first'}>
      <Switch
        label={setting.label}
        testId="settings-page-notify-sound"
        checked={sound}
        disabled={!enabled}
        onChange={(next) => void patch({ notify_sound: next })}
      />
    </SettingRow>
  )
}

/** Shows one notification now, whatever the window's state, with the sound setting applied. */
export function TestNotificationSetting({ setting }: SettingRowProps): React.JSX.Element {
  const [busy, setBusy] = useState(false)
  // The round trip can land after the page has gone.
  const mounted = useRef(true)
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])

  const send = (): void => {
    setBusy(true)
    void window.api.app.testNotification().then(
      (result) => {
        if (!mounted.current) return
        setBusy(false)
        showSnackbar(
          result.shown
            ? 'Test notification sent.'
            : 'Windows notifications are not available here.'
        )
      },
      () => {
        if (!mounted.current) return
        setBusy(false)
        showSnackbar('Could not send a test notification.')
      }
    )
  }

  return (
    <SettingRow setting={setting}>
      <Button variant="outlined" size="sm" disabled={busy} data-testid="settings-page-test-notification" onClick={send}>
        Send a test
      </Button>
    </SettingRow>
  )
}
