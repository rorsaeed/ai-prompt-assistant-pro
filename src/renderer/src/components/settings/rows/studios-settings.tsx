import { useState } from 'react'
import { providerLabel, type StudioProviderOverride } from '@shared/config'
import { currentProvider, selectedModels, useConfigStore } from '../../../stores/config'
import { useLocalEnhancerOwnNames } from '../../../stores/local-enhancer-models'
import { resolveStudioProvider } from '../../../stores/studio-provider'
import { CloudIcon } from '../../icons'
import { ModelPickerDialog } from '../../sidebar/QuickSettings'
import { Button, SegmentedControl } from '../../ui/controls'
import { SettingRow } from '../SettingRow'
import type { SettingRowProps } from '../settings-registry'
import { PickerButton } from './chat-settings'

/**
 * The Studios section's rows: SVG Studio and Bulk Analysis run with a provider and model of their own, or
 * with the chat's (`svg_studio_provider_override`, `bulk_analysis_provider_override`), chosen with the model
 * picker the Workspace panel opens, detached from the chat.
 */

type OverrideStudio = 'svg' | 'bulk'
type ProviderMode = 'chat' | 'own'

const OVERRIDE_NAMES: Record<OverrideStudio, string> = { svg: 'SVG Studio', bulk: 'Bulk Analysis' }

function useOverride(studio: OverrideStudio): StudioProviderOverride | null {
  return useConfigStore((s) =>
    studio === 'svg'
      ? (s.config?.svg_studio_provider_override ?? null)
      : (s.config?.bulk_analysis_provider_override ?? null)
  )
}

function patchOverride(studio: OverrideStudio, next: StudioProviderOverride | null): void {
  const { patch } = useConfigStore.getState()
  void patch(
    studio === 'svg'
      ? { svg_studio_provider_override: next }
      : { bulk_analysis_provider_override: next }
  )
}

/** "Provider": follow the chat's, or a provider and model of the studio's own. */
function ProviderOverrideSetting({ setting, studio }: SettingRowProps & { studio: OverrideStudio }): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const override = useOverride(studio)
  const [open, setOpen] = useState(false)
  const resolved = resolveStudioProvider(config, override, OVERRIDE_NAMES[studio])
  const value: ProviderMode = override === null ? 'chat' : 'own'
  // One of the user's own files by its display name, never its opaque id.
  const ownNames = useLocalEnhancerOwnNames()
  const chat = currentProvider(config)
  const start = override ?? { provider: chat, model: selectedModels(config, chat)[0] ?? null }
  const hint =
    resolved.notice ??
    (override === null
      ? <>Uses the chat provider: <bdi>{providerLabel(chat, config?.custom_providers)}</bdi></>
      : setting.hint)
  return (
    <SettingRow setting={setting} hint={hint} hintLive>
      <SegmentedControl<ProviderMode>
        label={`${OVERRIDE_NAMES[studio]}: ${setting.label}`}
        size="sm"
        testId={`settings-page-${studio}-provider`}
        value={value}
        onChange={(next) => {
          if (next === 'chat') patchOverride(studio, null)
          else setOpen(true)
        }}
        options={[
          { value: 'chat', label: 'Follow chat', testId: `settings-page-${studio}-provider-chat` },
          { value: 'own', label: 'Choose…', testId: `settings-page-${studio}-provider-own` }
        ]}
      />
      {override === null ? null : (
        <PickerButton
          icon={<CloudIcon size={14} />}
          value={`${providerLabel(override.provider, config?.custom_providers)} · ${ownNames(override.model)}`}
          name={`${OVERRIDE_NAMES[studio]} provider`}
          testId={`settings-page-${studio}-provider-pick`}
          onOpen={() => setOpen(true)}
        />
      )}
      <ModelPickerDialog
        open={open}
        onClose={() => setOpen(false)}
        choice={{
          provider: start.provider,
          model: start.model,
          follows: override === null,
          onPick: (provider, model) => patchOverride(studio, { provider, model })
        }}
      />
    </SettingRow>
  )
}

function RestoreOverrideSetting({ setting, studio }: SettingRowProps & { studio: OverrideStudio }): React.JSX.Element {
  const override = useOverride(studio)
  return (
    <SettingRow setting={setting} hintLive hint={override === null ? 'Already the app default' : setting.hint}>
      <Button
        variant="outlined"
        size="sm"
        disabled={override === null}
        data-testid={`settings-page-${studio}-restore`}
        onClick={() => patchOverride(studio, null)}
      >
        Restore
      </Button>
    </SettingRow>
  )
}

export function SvgProviderSetting({ setting }: SettingRowProps): React.JSX.Element {
  return <ProviderOverrideSetting setting={setting} studio="svg" />
}
export function SvgRestoreSetting({ setting }: SettingRowProps): React.JSX.Element {
  return <RestoreOverrideSetting setting={setting} studio="svg" />
}
export function BulkProviderSetting({ setting }: SettingRowProps): React.JSX.Element {
  return <ProviderOverrideSetting setting={setting} studio="bulk" />
}
export function BulkRestoreSetting({ setting }: SettingRowProps): React.JSX.Element {
  return <RestoreOverrideSetting setting={setting} studio="bulk" />
}
