import { useState, type ReactNode } from 'react'
import { providerLabel } from '@shared/config'
import { currentProvider, useConfigStore } from '../../../stores/config'
import { useLocalEnhancerOwnNames } from '../../../stores/local-enhancer-models'
import { usePromptStore } from '../../../stores/prompts'
import { ArticleIcon, BuildIcon, CloudIcon, ExpandMoreIcon, MemoryIcon, MosaicIcon } from '../../icons'
import { PromptBuilderDialog } from '../../prompts/PromptBuilder'
import { SystemPromptBrowser } from '../../prompts/SystemPromptBrowser'
import {
  ModelPickerDialog,
  ProviderPickerDialog,
  SystemPromptPickerDialog,
  modelChipLabel,
  systemPromptChipLabel
} from '../../sidebar/QuickSettings'
import { AutoSystemPromptSwitch, OutputTypeControl } from '../../sidebar/settings-controls'
import { Button } from '../../ui/controls'
import { SettingRow } from '../SettingRow'
import type { SettingRowProps } from '../settings-registry'

/**
 * The Chat & system prompts section's rows. The provider, the models and the
 * system prompt open the quick pickers the Workspace panel's strip opens (`QuickSettings`),
 * so they are chosen, and stored, exactly as there; the chat's provider and model also stay
 * on the panel and the composer. Auto System Prompt and the output type are the panel's own
 * controls (`settings-controls`).
 */

/** A row's current value on a button that opens its picker. */
export function PickerButton({
  icon,
  value,
  name,
  testId,
  onOpen
}: {
  icon: ReactNode
  value: string
  name: string
  testId: string
  onOpen: () => void
}): React.JSX.Element {
  return (
    <Button
      variant="outlined"
      size="sm"
      aria-haspopup="dialog"
      aria-label={`${name}: ${value}`}
      data-testid={testId}
      onClick={onOpen}
    >
      {icon}
      <span className="settings-page-value" dir="auto">
        {value}
      </span>
      <ExpandMoreIcon size={14} />
    </Button>
  )
}

export function ChatProviderSetting({ setting }: SettingRowProps): React.JSX.Element {
  const provider = useConfigStore((s) => providerLabel(currentProvider(s.config), s.config?.custom_providers))
  const [open, setOpen] = useState(false)
  return (
    <SettingRow setting={setting}>
      <PickerButton
        icon={<CloudIcon size={14} />}
        value={provider}
        name="Provider"
        testId="settings-page-chat-provider"
        onOpen={() => setOpen(true)}
      />
      <ProviderPickerDialog open={open} onClose={() => setOpen(false)} />
    </SettingRow>
  )
}

export function ChatModelsSetting({ setting }: SettingRowProps): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  // One of the user's own files by its display name, never its opaque id.
  const ownNames = useLocalEnhancerOwnNames()
  const [open, setOpen] = useState(false)
  return (
    <SettingRow setting={setting}>
      <PickerButton
        icon={<MemoryIcon size={14} />}
        value={ownNames(modelChipLabel(config))}
        name="Model"
        testId="settings-page-chat-models"
        onOpen={() => setOpen(true)}
      />
      <ModelPickerDialog open={open} onClose={() => setOpen(false)} />
    </SettingRow>
  )
}

export function AutoSystemPromptSetting({ setting }: SettingRowProps): React.JSX.Element {
  return (
    <SettingRow setting={setting}>
      <AutoSystemPromptSwitch testId="settings-page-auto-system-prompt" />
    </SettingRow>
  )
}

export function OutputTypeSetting({ setting }: SettingRowProps): React.JSX.Element {
  return (
    <SettingRow setting={setting}>
      <OutputTypeControl place="page" />
    </SettingRow>
  )
}

export function DefaultSystemPromptSetting({ setting }: SettingRowProps): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const currentPromptName = usePromptStore((s) => s.currentPromptName)
  const [open, setOpen] = useState(false)
  const auto = config?.auto_system_prompt ?? true
  return (
    <SettingRow
      setting={setting}
      hint={auto ? 'Used while Auto System Prompt is off; now the output type picks one' : setting.hint}
    >
      <PickerButton
        icon={<ArticleIcon size={14} />}
        value={systemPromptChipLabel(config, currentPromptName)}
        name="System prompt"
        testId="settings-page-system-prompt"
        onOpen={() => setOpen(true)}
      />
      <SystemPromptPickerDialog open={open} onClose={() => setOpen(false)} />
    </SettingRow>
  )
}

export function SystemPromptToolsSetting({ setting }: SettingRowProps): React.JSX.Element {
  const [browserOpen, setBrowserOpen] = useState(false)
  const [builderOpen, setBuilderOpen] = useState(false)
  return (
    <SettingRow setting={setting}>
      <Button variant="outlined" size="sm" data-testid="settings-page-browse-prompts" onClick={() => setBrowserOpen(true)}>
        <MosaicIcon size={14} />
        Browse all prompts
      </Button>
      <Button variant="outlined" size="sm" data-testid="settings-page-prompt-builder" onClick={() => setBuilderOpen(true)}>
        <BuildIcon size={14} />
        Prompt Builder
      </Button>
      <SystemPromptBrowser open={browserOpen} onClose={() => setBrowserOpen(false)} />
      <PromptBuilderDialog open={builderOpen} onClose={() => setBuilderOpen(false)} />
    </SettingRow>
  )
}
