import { useState } from 'react'
import { providerLabel } from '@shared/config'
import { currentProvider, useConfigStore } from '../../stores/config'
import { useLocalEnhancerOwnNames } from '../../stores/local-enhancer-models'
import { usePromptStore } from '../../stores/prompts'
import { IconButton } from '../ui/controls'
import { shortcutLabel } from '../../shortcuts'
import { ArticleIcon, CloudIcon, MemoryIcon, MenuIcon, SettingsIcon } from '../icons'
import {
  ModelPickerDialog,
  ProviderPickerDialog,
  SystemPromptPickerDialog,
  modelChipLabel,
  systemPromptChipLabel
} from './QuickSettings'

/**
 * `_MainScreenState._buildCollapsedRail`.
 *
 * The three settings that matter most stay one click away even when the sidebar is
 * collapsed — collapsing it must not put them further out of reach than they were
 * before it existed.
 *
 * Drawn in each design's manner: Signal's 44px
 * column sits on the window chrome with no card, as its inspector does; Workbench's is a
 * 48px card (the slot paints it, shell.css). From the top: expand, a divider, Provider,
 * Model and System prompt, and at the foot Settings, which also expands. The kit's icon
 * buttons are 30px in Signal and 32px in Workbench.
 */
export function CollapsedSettingsRail({
  onExpand
}: {
  onExpand: () => void
}): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const currentPromptName = usePromptStore((s) => s.currentPromptName)
  const [providerOpen, setProviderOpen] = useState(false)
  const [modelOpen, setModelOpen] = useState(false)
  const [promptOpen, setPromptOpen] = useState(false)
  // One of the user's own files by its display name, never its opaque id.
  const ownNames = useLocalEnhancerOwnNames()

  return (
    <div
      role="group"
      aria-label="Workspace"
      className="shell-settings-rail"
      data-testid="collapsed-settings-rail"
    >
      <IconButton
        label="Expand sidebar"
        tooltipKbd={shortcutLabel('toggleSettings')}
        onClick={onExpand}
        data-testid="rail-expand-sidebar"
      >
        <MenuIcon />
      </IconButton>
      <div className="shell-settings-rail-divider" aria-hidden />
      <IconButton
        label={`Provider: ${providerLabel(currentProvider(config), config?.custom_providers)}`}
        onClick={() => setProviderOpen(true)}
      >
        <CloudIcon />
      </IconButton>
      <IconButton label={`Model: ${ownNames(modelChipLabel(config))}`} onClick={() => setModelOpen(true)}>
        <MemoryIcon />
      </IconButton>
      <IconButton
        label={`System prompt: ${systemPromptChipLabel(config, currentPromptName)}`}
        onClick={() => setPromptOpen(true)}
      >
        <ArticleIcon />
      </IconButton>
      <div className="flex-1" />
      <IconButton label="Expand sidebar" onClick={onExpand} className="shell-settings-rail-foot">
        <SettingsIcon />
      </IconButton>

      <ProviderPickerDialog open={providerOpen} onClose={() => setProviderOpen(false)} />
      <ModelPickerDialog open={modelOpen} onClose={() => setModelOpen(false)} />
      <SystemPromptPickerDialog open={promptOpen} onClose={() => setPromptOpen(false)} />
    </div>
  )
}
