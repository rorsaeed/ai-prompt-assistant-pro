import { ApiSettingsContent } from '../../sidebar/ApiSettingsContent'
import { SettingRow } from '../SettingRow'
import type { SettingRowProps } from '../settings-registry'

/**
 * The Providers & models section's row: API Settings' own content, drawn inline.
 * It is the component the API Settings dialog wraps, so every provider, its URL, key and
 * options, the custom providers (added, edited, deleted), the CLI engines and the Local
 * Enhancer's advanced settings work here exactly as there, through the same store calls.
 */
export function ProvidersSetting({ setting }: SettingRowProps): React.JSX.Element {
  return (
    <SettingRow setting={setting} layout="block">
      <ApiSettingsContent host="page" open />
    </SettingRow>
  )
}
