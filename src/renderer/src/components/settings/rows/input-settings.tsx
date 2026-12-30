import { useState } from 'react'
import { shortcutLabel } from '../../../shortcuts'
import { KeyboardShortcutsDialog } from '../../dialogs/KeyboardShortcutsDialog'
import { KeyboardIcon } from '../../icons'
import { SendWithEnterSwitch } from '../../sidebar/settings-controls'
import { Button } from '../../ui/controls'
import { SettingRow } from '../SettingRow'
import type { SettingRowProps } from '../settings-registry'

/**
 * The Input & keyboard section's rows. Both write and open exactly what the
 * composer's send-key menu, the Workspace panel and the shortcuts sheet do: `send_with_enter`
 * through the Workspace panel's own switch, and the Keyboard Shortcuts dialog.
 */

export function SendWithEnterSetting({ setting }: SettingRowProps): React.JSX.Element {
  return (
    <SettingRow setting={setting}>
      <SendWithEnterSwitch testId="settings-page-send-with-enter" />
    </SettingRow>
  )
}

export function KeyboardShortcutsSetting({ setting }: SettingRowProps): React.JSX.Element {
  const [open, setOpen] = useState(false)
  return (
    <SettingRow setting={setting}>
      <Button
        variant="outlined"
        size="sm"
        tooltip="Keyboard Shortcuts"
        tooltipKbd={shortcutLabel('showShortcuts')}
        data-testid="settings-page-open-shortcuts"
        onClick={() => setOpen(true)}
      >
        <KeyboardIcon size={14} />
        Show shortcuts
      </Button>
      <KeyboardShortcutsDialog open={open} onClose={() => setOpen(false)} />
    </SettingRow>
  )
}
