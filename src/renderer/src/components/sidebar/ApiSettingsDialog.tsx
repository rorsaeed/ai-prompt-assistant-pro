import { useRef } from 'react'
import { useInRouterContext, useNavigate } from 'react-router-dom'
import { Dialog, DialogTitle } from '../ui/Dialog'
import { Button, IconButton } from '../ui/controls'
import { CloseIcon, SettingsIcon } from '../icons'
import { settingsRoute } from '../settings/settings-registry'
import { ApiSettingsContent } from './ApiSettingsContent'

/**
 * API Settings dialog.
 *
 * The dialog is a frame — the title, the sub-text, "Open in Settings" and Close —
 * around `ApiSettingsContent`, which the Settings page's providers section draws too. Every
 * opener (the Workspace panel's Model section, the composers' and the studios' "add key"
 * buttons) mounts its own copy, exactly as before.
 */
export function ApiSettingsDialog({
  open,
  onClose,
  onSettings,
  stacked = false
}: {
  open: boolean
  onClose: () => void
  /** Goes to the Settings page in place of a plain step there, for an opener that has more to do (the setup page). */
  onSettings?: (to: string) => void
  /** Opened over another dialog (the Studio's model Library): it dims that one too. */
  stacked?: boolean
}): React.JSX.Element {
  const headRef = useRef<HTMLDivElement>(null)
  return (
    <Dialog
      open={open}
      onClose={onClose}
      label="API Provider Settings"
      maxWidth={760}
      maxHeight={720}
      stacked={stacked}
      testId="api-settings"
      // Focus starts on the open row, or on the first row when none is open — looked for in
      // this dialog only, so a copy of the rows elsewhere (the Settings page) is never chosen.
      initialFocus={() => {
        const root = headRef.current?.closest<HTMLElement>('[data-testid="api-settings"]')
        if (root === null || root === undefined) return true
        return (
          root.querySelector<HTMLElement>('.api-row[data-selected="true"] .api-row-main') ??
          root.querySelector<HTMLElement>('.api-row-main') ??
          true
        )
      }}
    >
      <div className="api-head" ref={headRef}>
        <div className="api-head-text">
          <DialogTitle>API Provider Settings</DialogTitle>
          <p className="api-head-sub">
            Switch a provider on to list it in the provider menu, and choose one to set its URL and API key.
            Keys are kept by the app and never shown again once saved.
          </p>
        </div>
        <OpenInSettings onClose={onClose} onSettings={onSettings} />
        <IconButton label="Close" onClick={onClose}>
          <CloseIcon size={18} />
        </IconButton>
      </div>
      <ApiSettingsContent host="dialog" open={open} onClose={onClose} />
    </Dialog>
  )
}

interface OpenInSettingsProps {
  onClose: () => void
  onSettings: ((to: string) => void) | undefined
}

/**
 * "Open in Settings": the same content on the Settings page's providers section,
 * where it stays open beside the rest. Drawn only inside the app's router; a dialog rendered on
 * its own (a component test) has nowhere to go.
 */
function OpenInSettings(props: OpenInSettingsProps): React.JSX.Element | null {
  return useInRouterContext() ? <OpenInSettingsButton {...props} /> : null
}

function OpenInSettingsButton({ onClose, onSettings }: OpenInSettingsProps): React.JSX.Element {
  const navigate = useNavigate()
  return (
    <Button
      variant="text"
      size="sm"
      className="api-head-link"
      data-testid="api-settings-open-in-settings"
      onClick={() => {
        onClose()
        const to = settingsRoute('providers')
        if (onSettings === undefined) void navigate(to)
        else onSettings(to)
      }}
    >
      <SettingsIcon size={14} />
      Open in Settings
    </Button>
  )
}
