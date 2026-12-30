import { useState } from 'react'

import { useChatStore } from '../../stores/chat'
import { useConfigStore } from '../../stores/config'
import { useHistoryStore } from '../../stores/history'
import { patchAppearance } from '../../theme/theme-transition'
import { CleaningIcon, DeleteForeverIcon, ImageIcon, VideocamIcon } from '../icons'
import { asThemeMode, THEME_MODE_CYCLE, THEME_MODE_NAMES, ThemeModeIcon, type ThemeMode } from '../shell/NavPane'
import { ConfirmDialog } from '../ui/ConfirmDialog'
import { Button, SegmentedControl, Switch } from '../ui/controls'
import { showSnackbar } from '../ui/Snackbar'

/**
 * The settings controls the Workspace panel and the Settings page both show,
 * moved out of `Sidebar.tsx` so the two places render the same component and write through
 * the same store call. Each takes the test id (and, where it matters, the class) of the
 * place it is shown in: the panel keeps its ids, the page uses `settings-page-` ones.
 *
 * Nothing here calls `useDesign`; a design difference is the caller's sheet's business.
 */

// ═══════════════════════════════════════════════════
// The prompt writer's system prompt
// ═══════════════════════════════════════════════════

export function AutoSystemPromptSwitch({ testId }: { testId?: string }): React.JSX.Element {
  const checked = useConfigStore((s) => s.config?.auto_system_prompt ?? true)
  const patch = useConfigStore((s) => s.patch)
  return (
    <Switch
      label="Auto System Prompt"
      testId={testId}
      checked={checked}
      onChange={(next) => void patch({ auto_system_prompt: next })}
    />
  )
}

/** Image or video: which system prompt Auto System Prompt picks, on the panel or the page. */
export function OutputTypeControl({
  place,
  className
}: {
  place: 'panel' | 'page'
  className?: string
}): React.JSX.Element {
  const outputType = useConfigStore((s) => (s.config?.generation_output_type === 'video' ? 'video' : 'image'))
  const patch = useConfigStore((s) => s.patch)
  return (
    <SegmentedControl
      label="Generation output type"
      className={className}
      value={outputType}
      onChange={(value) => void patch({ generation_output_type: value })}
      options={(['image', 'video'] as const).map((value) => ({
        value,
        label: (
          <>
            {value === 'image' ? <ImageIcon size={14} /> : <VideocamIcon size={14} />}
            {value === 'image' ? 'Image' : 'Video'}
          </>
        ),
        ariaLabel: value === 'image' ? 'Image' : 'Video',
        testId: place === 'panel' ? `output-type-${value}` : `settings-page-output-type-${value}`
      }))}
    />
  )
}

// ═══════════════════════════════════════════════════
// Appearance & input
// ═══════════════════════════════════════════════════

/** System / Light / Dark. A change plays the theme-change reveal from the pressed segment. */
export function ThemeModeControl({ testId, className }: { testId: string; className?: string }): React.JSX.Element {
  const themeMode = useConfigStore((s) => s.config?.theme_mode)
  return (
    <SegmentedControl<ThemeMode>
      label="Theme mode"
      testId={testId}
      className={className}
      value={asThemeMode(themeMode)}
      onChange={(value) => void patchAppearance({ theme_mode: value })}
      options={THEME_MODE_CYCLE.map((value) => ({
        value,
        label: (
          <>
            <ThemeModeIcon mode={value} size={14} />
            {THEME_MODE_NAMES[value]}
          </>
        ),
        ariaLabel: THEME_MODE_NAMES[value]
      }))}
    />
  )
}

export function SendWithEnterSwitch({ testId }: { testId: string }): React.JSX.Element {
  const checked = useConfigStore((s) => s.config?.send_with_enter ?? false)
  const patch = useConfigStore((s) => s.patch)
  return (
    <Switch
      label="Send with Enter"
      testId={testId}
      checked={checked}
      onChange={(next) => void patch({ send_with_enter: next })}
    />
  )
}

// ═══════════════════════════════════════════════════
// Data management
// ═══════════════════════════════════════════════════

/**
 * "Delete Temporary Files", behind its confirm. `onDone` runs once MAIN has deleted them (the
 * Settings page refreshes its usage table).
 */
export function DeleteTempFilesAction({
  testId,
  className,
  onDone
}: {
  testId: string
  className?: string
  onDone?: () => void
}): React.JSX.Element {
  const [confirming, setConfirming] = useState(false)
  return (
    <>
      <Button variant="outlined" size="sm" className={className} onClick={() => setConfirming(true)} data-testid={testId}>
        <CleaningIcon size={14} />
        Delete Temporary Files
      </Button>
      <ConfirmDialog
        open={confirming}
        title="Delete Temporary Files?"
        label="Delete Temporary Files?"
        message={
          <span className="whitespace-pre-line">
            {'This will delete all uploaded images and videos stored in temporary folders. Attachments referenced in conversations will no longer be viewable.\n\nThis action cannot be undone.'}
          </span>
        }
        confirmLabel="Delete"
        destructive
        maxWidth={440}
        onCancel={() => setConfirming(false)}
        onConfirm={() => {
          setConfirming(false)
          void window.api.files.deleteTemp().then((count) => {
            showSnackbar(`Deleted ${count} temporary file(s).`)
            onDone?.()
          })
        }}
      />
    </>
  )
}

/**
 * "Delete All Data", behind its confirm: every conversation. `onDone` runs
 * once everything is deleted and reloaded.
 */
export function DeleteAllDataAction({
  testId,
  className,
  onDone
}: {
  testId: string
  className?: string
  onDone?: () => void
}): React.JSX.Element {
  const startNewChat = useChatStore((s) => s.startNewChat)
  const reloadAll = useHistoryStore((s) => s.reloadAll)
  const [confirming, setConfirming] = useState(false)
  return (
    <>
      <Button variant="danger" size="sm" className={className} onClick={() => setConfirming(true)} data-testid={testId}>
        <DeleteForeverIcon size={14} />
        Delete All Data
      </Button>
      <ConfirmDialog
        open={confirming}
        title="Delete All Data?"
        label="Delete All Data?"
        message={
          <span className="whitespace-pre-line">
            {'This will permanently delete ALL conversations, folders, and temporary files (uploaded images and videos).\n\nThis action cannot be undone.'}
          </span>
        }
        confirmLabel="Delete Everything"
        destructive
        maxWidth={440}
        onCancel={() => setConfirming(false)}
        onConfirm={() => {
          setConfirming(false)
          void (async () => {
            await window.api.files.deleteAllData()
            startNewChat()
            await reloadAll()
            showSnackbar('All conversations and temporary files deleted.')
            onDone?.()
          })()
        }}
      />
    </>
  )
}
