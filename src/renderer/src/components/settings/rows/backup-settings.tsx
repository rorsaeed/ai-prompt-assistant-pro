import { useState } from 'react'
import {
  DEFAULT_DESIGN_STYLE,
  DEFAULT_THEME_NAME,
  type RedactedConfig
} from '@shared/config'
import type { SettingsImportPreview } from '@shared/ipc'
import { resetSettingsSections, type SettingsImportRefusal, type SettingsImportWarning } from '@shared/settings-file'
import { useConfigStore, type AppearancePatch } from '../../../stores/config'
import { useShellStore } from '../../../stores/shell'
import { patchAppearance } from '../../../theme/theme-transition'
import { DownloadIcon, RestoreIcon, UploadFileIcon, WarningAmberIcon } from '../../icons'
import { ConfirmDialog } from '../../ui/ConfirmDialog'
import { Button } from '../../ui/controls'
import { showSnackbar } from '../../ui/Snackbar'
import { SettingRow } from '../SettingRow'
import { settingsSection, type SettingRowProps } from '../settings-registry'

/**
 * The Storage & data section's Backup group: export the settings to a file,
 * import a file (a preview of what changes, then a confirm), and reset the settings to their
 * defaults (a confirm that lists what is kept). MAIN shows the file dialogs, reads and writes the
 * file and decides every value; the renderer sends intent only and never sees a path. A change of
 * design, mode or theme goes through `patchAppearance` first, so the theme transition runs once.
 */

type ReadyPreview = Extract<SettingsImportPreview, { status: 'ready' }>

/** `defaultConfig`'s design, mode, theme and accent (`settings-backup-ui.test.ts` holds them to it). */
export const DEFAULT_APPEARANCE: Required<AppearancePatch> = {
  design_style: DEFAULT_DESIGN_STYLE,
  theme_mode: 'system',
  theme_name: DEFAULT_THEME_NAME,
  custom_accent_color: ''
}

const APPEARANCE_KEYS = ['design_style', 'theme_mode', 'theme_name', 'custom_accent_color'] as const

/** The appearance keys a reset changes: those not already at their defaults. */
export function appearanceReset(config: RedactedConfig | null): AppearancePatch {
  const out: AppearancePatch = {}
  for (const key of APPEARANCE_KEYS) {
    if (config === null || config[key] !== DEFAULT_APPEARANCE[key]) {
      Object.assign(out, { [key]: DEFAULT_APPEARANCE[key] })
    }
  }
  return out
}

/** After MAIN replaced the whole config: the store takes it, and the shell its stored layout. */
function adoptConfig(config: RedactedConfig): void {
  useConfigStore.getState().replace(config)
  useShellStore.getState().adoptLayout({
    historyVisible: config.history_panel_visible,
    historyWidth: config.history_panel_width,
    settingsCollapsed: config.settings_sidebar_collapsed,
    settingsWidth: config.settings_sidebar_width,
    navCollapsed: config.nav_pane_collapsed
  })
}

function settingsCount(count: number): string {
  return count === 1 ? '1 setting' : `${count.toLocaleString()} settings`
}

/** "Export settings…": MAIN's save dialog, then the file. */
export function ExportSettingsSetting({ setting }: SettingRowProps): React.JSX.Element {
  const [busy, setBusy] = useState(false)
  return (
    <SettingRow setting={setting}>
      <Button
        variant="outlined"
        size="sm"
        disabled={busy}
        data-testid="settings-page-export-settings"
        onClick={() => {
          setBusy(true)
          void window.api.storage
            .exportSettings()
            .then(
              (result) => {
                if (result.status === 'saved') showSnackbar(`Settings exported to ${result.fileName ?? 'the file'}.`)
              },
              () => showSnackbar('The settings could not be exported.')
            )
            .finally(() => setBusy(false))
        }}
      >
        <DownloadIcon size={14} />
        Export settings…
      </Button>
    </SettingRow>
  )
}

const REFUSALS: Record<SettingsImportRefusal, string> = {
  unreadable: 'That file could not be read as a settings file.',
  'too-large': 'That file is too large to be a settings file.',
  'not-settings': 'That file is not an AI Prompt Writer settings file.',
  'newer-version': 'That settings file comes from a newer version of the app. Update the app, then import it.'
}

function exportedOn(iso: string): string | null {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return null
  return new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(date)
}

/** One change the preview names, as a sentence. */
function warningText(warning: SettingsImportWarning): React.JSX.Element {
  switch (warning.kind) {
    case 'provider-address':
      return (
        <>
          <bdi>{warning.provider}</bdi>
          {' would send its requests, and any key you give it later, to '}
          <bdi dir="ltr">{warning.host}</bdi>.
        </>
      )
    case 'unsloth-server-tools-on':
      return <>Unsloth Studio could search the web and run code on this computer while it answers, with no card from the app and no question from Studio.</>
  }
}

function warningKey(warning: SettingsImportWarning): string {
  return warning.kind === 'provider-address' ? `${warning.kind}:${warning.provider}` : warning.kind
}

/** The changes that lower a guard or send data somewhere new, named before they are confirmed. */
function ImportWarnings({ warnings }: { warnings: readonly SettingsImportWarning[] }): React.JSX.Element | null {
  if (warnings.length === 0) return null
  return (
    <div className="settings-page-backup-warnings" role="note" data-testid="settings-page-import-warnings">
      <p className="settings-page-backup-warnings-lead">
        <WarningAmberIcon size={16} />
        <span>Check these before you import:</span>
      </p>
      <ul className="settings-page-backup-list">
        {warnings.map((warning) => (
          <li key={warningKey(warning)} data-testid={`settings-page-import-warning-${warning.kind}`}>
            {warningText(warning)}
          </li>
        ))}
      </ul>
    </div>
  )
}

function ImportPreview({ preview }: { preview: ReadyPreview }): React.JSX.Element {
  const date = exportedOn(preview.exportedAt)
  return (
    <div className="settings-page-backup" data-testid="settings-page-import-preview">
      <p className="settings-page-backup-note">
        <bdi>{preview.fileName}</bdi>
        {preview.appVersion.length > 0 ? (
          <>
            {', from version '}
            <bdi dir="ltr">{preview.appVersion}</bdi>
          </>
        ) : null}
        {date !== null ? (
          <>
            {', exported '}
            <bdi>{date}</bdi>
          </>
        ) : null}
        .
      </p>
      {preview.total === 0 ? (
        <p className="settings-page-backup-lead" data-testid="settings-page-import-total">
          This file holds the settings this computer already has. Nothing would change.
        </p>
      ) : (
        <>
          <p className="settings-page-backup-lead" data-testid="settings-page-import-total">
            {settingsCount(preview.total)} will change:
          </p>
          <ul className="settings-page-backup-list settings-page-backup-counts" data-testid="settings-page-import-sections">
            {preview.sections.map(({ section, count }) => (
              <li key={section} data-testid={`settings-page-import-section-${section}`}>
                <span>{settingsSection(section).label}</span>
                <bdi className="settings-page-backup-count">{settingsCount(count)}</bdi>
              </li>
            ))}
          </ul>
          <ImportWarnings warnings={preview.warnings} />
        </>
      )}
      {preview.skippedProviders.length > 0 ? (
        <p className="settings-page-backup-note" data-testid="settings-page-import-skipped">
          {'Skipped, not set up on this computer: '}
          {preview.skippedProviders.map((name, index) => (
            <span key={name}>
              {index > 0 ? ', ' : null}
              <bdi>{name}</bdi>
            </span>
          ))}
          . Add them under Providers, then import again to bring their settings.
        </p>
      ) : null}
      {preview.ignored > 0 ? (
        <p className="settings-page-backup-note" data-testid="settings-page-import-ignored">
          {preview.ignored === 1
            ? 'One value this version does not accept is left as it is.'
            : `${preview.ignored.toLocaleString()} values this version does not accept are left as they are.`}
        </p>
      ) : null}
      <p className="settings-page-backup-note">
        API keys, this computer&apos;s folders and programs, and the window&apos;s place stay as they are.
      </p>
    </div>
  )
}

/** "Import settings…": MAIN's open dialog, a preview, and nothing changes until it is confirmed. */
export function ImportSettingsSetting({ setting }: SettingRowProps): React.JSX.Element {
  const [reading, setReading] = useState(false)
  const [applying, setApplying] = useState(false)
  const [preview, setPreview] = useState<ReadyPreview | null>(null)

  const choose = (): void => {
    setReading(true)
    void window.api.storage
      .previewSettingsImport()
      .then(
        (result) => {
          if (result.status === 'ready') setPreview(result)
          else if (result.status === 'refused') showSnackbar(REFUSALS[result.reason])
        },
        () => showSnackbar('The settings file could not be read.')
      )
      .finally(() => setReading(false))
  }

  const cancel = (): void => {
    setPreview(null)
    void window.api.storage.discardSettingsImport().catch(() => undefined)
  }

  const confirm = async (): Promise<void> => {
    if (preview === null) return
    setApplying(true)
    try {
      if (Object.keys(preview.appearance).length > 0) await patchAppearance(preview.appearance)
      const result = await window.api.storage.applySettingsImport(preview.token)
      if (result.status === 'applied') {
        adoptConfig(result.config)
        showSnackbar(`Imported ${settingsCount(preview.total)}.`)
      } else {
        showSnackbar('That import is no longer waiting. Choose the file again.')
      }
    } catch {
      showSnackbar('The settings could not be imported.')
    } finally {
      setApplying(false)
      setPreview(null)
    }
  }

  return (
    <SettingRow setting={setting}>
      <Button
        variant="outlined"
        size="sm"
        disabled={reading || applying}
        data-testid="settings-page-import-settings"
        onClick={choose}
      >
        <UploadFileIcon size={14} />
        Import settings…
      </Button>
      <ConfirmDialog
        open={preview !== null}
        title="Import these settings?"
        label="Import these settings?"
        confirmLabel="Import"
        busy={applying || preview?.total === 0}
        testId="settings-page-import-dialog"
        maxWidth={520}
        onCancel={cancel}
        onConfirm={() => void confirm()}
      >
        {preview !== null ? <ImportPreview preview={preview} /> : null}
      </ConfirmDialog>
    </SettingRow>
  )
}

/** What a reset keeps, in the user's words; the rule is `SETTING_KEY_RULES`' `reset: false`. */
export const RESET_KEEPS: readonly string[] = [
  'API keys and provider addresses',
  'Custom providers',
  'The chat provider, the selected models and each provider’s options',
  'Conversations, prompts and generated files'
]

/** "Reset settings to defaults…", behind a confirm that lists what is reset and what is kept. */
export function ResetSettingsSetting({ setting }: SettingRowProps): React.JSX.Element {
  const [confirming, setConfirming] = useState(false)
  const [busy, setBusy] = useState(false)

  const reset = async (): Promise<void> => {
    setBusy(true)
    try {
      const appearance = appearanceReset(useConfigStore.getState().config)
      if (Object.keys(appearance).length > 0) await patchAppearance(appearance)
      const result = await window.api.storage.resetSettings()
      adoptConfig(result.config)
      showSnackbar('Settings reset to their defaults.')
    } catch {
      showSnackbar('The settings could not be reset.')
    } finally {
      setBusy(false)
      setConfirming(false)
    }
  }

  return (
    <SettingRow setting={setting}>
      <Button
        variant="outlined"
        size="sm"
        disabled={busy}
        data-testid="settings-page-reset-settings"
        onClick={() => setConfirming(true)}
      >
        <RestoreIcon size={14} />
        Reset settings…
      </Button>
      <ConfirmDialog
        open={confirming}
        title="Reset settings to defaults?"
        label="Reset settings to defaults?"
        message="Every setting in these sections goes back to how a new installation starts. This cannot be undone, but an exported settings file can bring them back."
        confirmLabel="Reset"
        destructive
        busy={busy}
        testId="settings-page-reset-dialog"
        maxWidth={520}
        onCancel={() => setConfirming(false)}
        onConfirm={() => void reset()}
      >
        <div className="settings-page-backup">
          <p className="settings-page-backup-lead">Back to defaults</p>
          <ul className="settings-page-backup-list" data-testid="settings-page-reset-restored">
            {resetSettingsSections().map((id) => (
              <li key={id}>
                {settingsSection(id).label}
              </li>
            ))}
          </ul>
          <p className="settings-page-backup-lead">Kept as they are</p>
          <ul className="settings-page-backup-list" data-testid="settings-page-reset-kept">
            {RESET_KEEPS.map((item) => (
              <li key={item}>
                {item}
              </li>
            ))}
          </ul>
        </div>
      </ConfirmDialog>
    </SettingRow>
  )
}
