import { useState } from 'react'
import { LOCAL_ENHANCER_LABEL } from '@shared/config'
import { LocalEnhancerModelsDialog } from '../../local-enhancer/LocalEnhancerModelsDialog'
import { Button } from '../../ui/controls'
import { SettingRow } from '../SettingRow'
import type { SettingRowProps } from '../settings-registry'

/**
 * Built-in AI · Text's model list from the Providers section — the same dialog the settings dialog and
 * the API Settings card open, drawn here in the row's own tree.
 */
export function LocalEnhancerModelsSetting({ setting }: SettingRowProps): React.JSX.Element {
  const [open, setOpen] = useState(false)
  return (
    <SettingRow setting={setting}>
      <Button
        variant="outlined"
        size="sm"
        aria-haspopup="dialog"
        aria-label={`Open the models of ${LOCAL_ENHANCER_LABEL}`}
        data-testid={`settings-page-${setting.id}-open`}
        onClick={() => setOpen(true)}
      >
        Open
      </Button>
      <LocalEnhancerModelsDialog open={open} onClose={() => setOpen(false)} />
    </SettingRow>
  )
}
