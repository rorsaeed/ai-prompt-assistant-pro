import { useEffect } from 'react'
import { TEMP_AUTO_CLEAN_DAYS, type TempAutoCleanDays } from '@shared/config'
import type { StorageFolderUsage, StorageOpenTarget } from '@shared/ipc'
import { useConfigStore } from '../../../stores/config'
import { useStorageStore } from '../../../stores/storage'
import { FolderOpenIcon, RefreshIcon } from '../../icons'
import { LocalEnhancerStorageControl } from '../../local-enhancer/LocalEnhancerStorageControl'
import { DeleteAllDataAction, DeleteTempFilesAction } from '../../sidebar/settings-controls'
import { Button, IconButton, Spinner } from '../../ui/controls'
import { Select } from '../../ui/Select'
import { showSnackbar } from '../../ui/Snackbar'
import { SettingRow } from '../SettingRow'
import type { SettingRowProps } from '../settings-registry'
import { STORAGE_FOLDER_LABELS, formatStorageBytes, formatStorageCount } from '../storage-format'

/**
 * The Storage & data section's rows: where the data lives, how much room each
 * folder takes, the automatic temp clean-up, the default save folder, and the Workspace panel's
 * two clean-up actions (the same buttons behind the same confirms), which refresh the table
 * once they have run. Every number and every folder is MAIN's: the renderer names a folder by
 * its id and never sends a path.
 */

/** Fetches the summary when a row that shows it appears; a walk in flight is joined. */
function useStorageSummary(): void {
  const refresh = useStorageStore((s) => s.refresh)
  useEffect(() => {
    void refresh()
  }, [refresh])
}

function openFolder(target: StorageOpenTarget): void {
  void window.api.storage.openFolder(target).then(
    (result) => {
      if (result.opened) return
      showSnackbar(result.error === 'missing' ? 'That folder has not been created yet.' : 'The folder could not be opened.')
    },
    () => showSnackbar('The folder could not be opened.')
  )
}

const refreshStorage = (): void => void useStorageStore.getState().refresh()

/** The data folder's path, and "Open folder". */
export function DataFolderSetting({ setting }: SettingRowProps): React.JSX.Element {
  useStorageSummary()
  const root = useStorageStore((s) => s.summary?.root ?? null)
  const failed = useStorageStore((s) => s.failed)
  const hint =
    root !== null ? (
      <bdi dir="ltr" className="settings-page-path" data-testid="settings-page-data-root">
        {root}
      </bdi>
    ) : failed ? (
      'The data folder could not be read'
    ) : (
      'Finding the data folder…'
    )
  return (
    <SettingRow setting={setting} hint={hint}>
      <Button variant="outlined" size="sm" data-testid="settings-page-open-data-folder" onClick={() => openFolder('root')}>
        <FolderOpenIcon size={14} />
        Open folder
      </Button>
    </SettingRow>
  )
}

/**
 * Where the Local Enhancer's models and runtime are kept — the same control the
 * provider's API Settings card draws.
 */
export function LocalEnhancerStorageSetting({ setting }: SettingRowProps): React.JSX.Element {
  return (
    <SettingRow setting={setting} layout="block">
      <LocalEnhancerStorageControl title={setting.label} showTitle={false} />
    </SettingRow>
  )
}

function UsageTable({ folders }: { folders: readonly StorageFolderUsage[] }): React.JSX.Element {
  const totalBytes = folders.reduce((sum, folder) => sum + folder.bytes, 0)
  const totalFiles = folders.reduce((sum, folder) => sum + folder.files, 0)
  const anyTruncated = folders.some((folder) => folder.truncated)
  const atLeast = (truncated: boolean, text: string): string => (truncated ? `≥ ${text}` : text)
  return (
    <table className="settings-page-storage-table" data-testid="settings-page-storage-table">
      <caption className="sr-only">Room taken by each folder</caption>
      <thead>
        <tr>
          <th scope="col">Folder</th>
          <th scope="col" className="settings-page-storage-number">
            Size
          </th>
          <th scope="col" className="settings-page-storage-number">
            Files
          </th>
          <th scope="col">
            <span className="sr-only">Open</span>
          </th>
        </tr>
      </thead>
      <tbody>
        {folders.map((folder) => {
          const label = STORAGE_FOLDER_LABELS[folder.id]
          return (
            <tr key={folder.id} data-testid={`settings-page-storage-row-${folder.id}`}>
              <th scope="row">
                {label}
              </th>
              <td className="settings-page-storage-number" data-testid={`settings-page-storage-size-${folder.id}`}>
                <bdi>{atLeast(folder.truncated, formatStorageBytes(folder.bytes))}</bdi>
              </td>
              <td className="settings-page-storage-number" data-testid={`settings-page-storage-files-${folder.id}`}>
                <bdi>{atLeast(folder.truncated, formatStorageCount(folder.files))}</bdi>
              </td>
              <td className="settings-page-storage-open">
                <IconButton
                  size="sm"
                  label={`Open ${label}`}
                  data-testid={`settings-page-storage-open-${folder.id}`}
                  onClick={() => openFolder(folder.id)}
                >
                  <FolderOpenIcon />
                </IconButton>
              </td>
            </tr>
          )
        })}
      </tbody>
      <tfoot>
        <tr>
          <th scope="row">Total</th>
          <td className="settings-page-storage-number" data-testid="settings-page-storage-total">
            <bdi>{atLeast(anyTruncated, formatStorageBytes(totalBytes))}</bdi>
          </td>
          <td className="settings-page-storage-number">
            <bdi>{atLeast(anyTruncated, formatStorageCount(totalFiles))}</bdi>
          </td>
          <td />
        </tr>
      </tfoot>
    </table>
  )
}

/** The usage table: each folder's size and file count, with Open, Refresh, loading and error. */
export function StorageUsageSetting({ setting }: SettingRowProps): React.JSX.Element {
  useStorageSummary()
  const summary = useStorageStore((s) => s.summary)
  const loading = useStorageStore((s) => s.loading)
  const failed = useStorageStore((s) => s.failed)
  return (
    <SettingRow setting={setting} layout="block">
      <div className="settings-page-row-actions">
        <Button
          variant="outlined"
          size="sm"
          disabled={loading}
          data-testid="settings-page-storage-refresh"
          onClick={refreshStorage}
        >
          {loading ? <Spinner size={14} /> : <RefreshIcon size={14} />}
          Refresh
        </Button>
      </div>
      {failed ? (
        <div className="settings-page-loading" role="alert" data-testid="settings-page-storage-error">
          {summary === null ? 'The folders could not be measured.' : 'The folders could not be measured again; these are the last numbers.'}
          <Button variant="outlined" size="sm" onClick={refreshStorage}>
            Try again
          </Button>
        </div>
      ) : null}
      {summary !== null ? (
        <UsageTable folders={summary.folders} />
      ) : failed ? null : (
        <div className="settings-page-loading" data-testid="settings-page-storage-loading">
          <Spinner label="Measuring the folders" size={14} />
          Measuring the folders…
        </div>
      )}
    </SettingRow>
  )
}

const AUTO_CLEAN_LABELS: Record<TempAutoCleanDays, string> = {
  0: 'Never',
  1: 'After 1 day',
  7: 'After 7 days',
  30: 'After 30 days'
}

function asAutoCleanDays(value: string): TempAutoCleanDays | null {
  return TEMP_AUTO_CLEAN_DAYS.find((days) => String(days) === value) ?? null
}

/** `temp_auto_clean_days`: Never (as always), or after 1, 7 or 30 days. */
export function TempAutoCleanSetting({ setting }: SettingRowProps): React.JSX.Element {
  const days = useConfigStore((s) => s.config?.temp_auto_clean_days ?? 0)
  const patch = useConfigStore((s) => s.patch)
  return (
    <SettingRow setting={setting}>
      <Select
        aria-label={setting.label}
        data-testid="settings-page-temp-auto-clean"
        value={String(days)}
        onValueChange={(value) => {
          const next = asAutoCleanDays(value)
          if (next !== null) void patch({ temp_auto_clean_days: next })
        }}
        options={TEMP_AUTO_CLEAN_DAYS.map((value) => ({ value: String(value), label: AUTO_CLEAN_LABELS[value] }))}
      />
    </SettingRow>
  )
}

/** `default_save_folder`: chosen in MAIN's own folder dialog, cleared by a patch to `null`. */
export function DefaultSaveFolderSetting({ setting }: SettingRowProps): React.JSX.Element {
  const folder = useConfigStore((s) => s.config?.default_save_folder ?? null)
  const patch = useConfigStore((s) => s.patch)
  const hint =
    folder !== null ? (
      <bdi dir="ltr" className="settings-page-path" data-testid="settings-page-save-folder-path">
        {folder}
      </bdi>
    ) : (
      setting.hint
    )
  return (
    <SettingRow setting={setting} hint={hint} hintLive>
      <Button
        variant="outlined"
        size="sm"
        data-testid="settings-page-save-folder-choose"
        onClick={() => {
          void window.api.storage.chooseSaveFolder().catch(() => showSnackbar('The folder could not be chosen.'))
        }}
      >
        <FolderOpenIcon size={14} />
        Choose…
      </Button>
      <Button
        variant="text"
        size="sm"
        disabled={folder === null}
        data-testid="settings-page-save-folder-clear"
        onClick={() => void patch({ default_save_folder: null })}
      >
        Clear
      </Button>
    </SettingRow>
  )
}

export function DeleteTempFilesSetting({ setting }: SettingRowProps): React.JSX.Element {
  return (
    <SettingRow setting={setting}>
      <DeleteTempFilesAction testId="settings-page-delete-temp-files" onDone={refreshStorage} />
    </SettingRow>
  )
}

export function DeleteAllDataSetting({ setting }: SettingRowProps): React.JSX.Element {
  return (
    <SettingRow setting={setting}>
      <DeleteAllDataAction testId="settings-page-delete-all-data" onDone={refreshStorage} />
    </SettingRow>
  )
}
