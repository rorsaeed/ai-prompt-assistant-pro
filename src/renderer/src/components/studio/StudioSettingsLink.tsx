import { useNavigate } from 'react-router-dom'
import { settingsRoute } from '../settings/settings-registry'
import { TuneIcon } from '../icons'
import { IconButton } from '../ui/controls'

/**
 * The small "Studio settings" action in a studio's header: one icon button beside
 * the header's own action, opening the Settings page at its Studios section, where what the
 * studio starts with (or which provider it uses) is chosen.
 */
export function StudioSettingsLink({ testId }: { testId: string }): React.JSX.Element {
  const navigate = useNavigate()
  return (
    <IconButton label="Studio settings" size="sm" data-testid={testId} onClick={() => void navigate(settingsRoute('studios'))}>
      <TuneIcon size={16} />
    </IconButton>
  )
}

/**
 * The one line a studio shows under its header when the provider chosen for it in Settings is
 * not available and the chat provider runs instead.
 */
export function StudioProviderNotice({ notice, testId }: { notice: string | null; testId: string }): React.JSX.Element | null {
  if (notice === null) return null
  return (
    <p className="studio-notice" role="status" dir="auto" data-testid={testId}>
      {notice}
    </p>
  )
}
