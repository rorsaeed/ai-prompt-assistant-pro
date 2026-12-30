import { LOCAL_ENHANCER_PROVIDER_ID, providerLabel } from '@shared/config'
import { currentProvider, selectedModels, useConfigStore } from '../../stores/config'
import { useGlobalDialogStore } from '../../stores/global-dialogs'
import { chooseManagedModel } from '../sidebar/QuickSettings'
import { LocalEnhancerModelsDialog } from './LocalEnhancerModelsDialog'

/**
 * The model list opened from the Workspace panel's *Manage models…* or the command palette, mounted once in the
 * shell. *Use this model* chooses among this provider's models as the panel does, keeping what else is ticked. It never changes the provider: opened from the palette
 * while Chat is on another one, it says which goes on answering. A picker mounts its own, because it may choose for
 * another part of the app.
 */
export function LocalEnhancerModelsHost(): React.JSX.Element {
  const open = useGlobalDialogStore((s) => s.textModelsOpen)
  const close = useGlobalDialogStore((s) => s.closeTextModels)
  const config = useConfigStore((s) => s.config)
  return (
    <LocalEnhancerModelsDialog
      open={open}
      onClose={close}
      chosenIds={selectedModels(config, LOCAL_ENHANCER_PROVIDER_ID)}
      onChoose={async (id) => {
        await chooseManagedModel(id)
        const provider = currentProvider(useConfigStore.getState().config)
        return provider === LOCAL_ENHANCER_PROVIDER_ID ? undefined : `Chat still uses ${providerLabel(provider, config?.custom_providers)}.`
      }}
    />
  )
}
