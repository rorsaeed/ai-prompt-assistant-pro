import { useEffect, useId, useMemo, useState } from 'react'
import { localEnhancerSettings, type LocalEnhancerStorageMode } from '@shared/local-enhancer'
import { LOCAL_ENHANCER_PROVIDER_ID } from '@shared/config'
import { providerConfigOf, useConfigStore } from '../../stores/config'
import { localEnhancerCatalogIds, useLocalEnhancerStore } from '../../stores/local-enhancer'

import { Button, Radio, TextField } from '../ui/controls'
import { showSnackbar } from '../ui/Snackbar'
import { FolderOpenIcon } from '../icons'

/**
 * Where the Local Enhancer keeps its model weights and its llama.cpp runtime: `local_enhancer_storage_mode` and `local_enhancer_custom_path`.
 *
 * It was the last section of the advanced settings dialog; it is now one control drawn in four
 * places — the Local Enhancer's API Settings card, the Settings page's *Storage & data* section,
 * the runtime and model download dialogs and, the model window — because the weights are 2–17 GB and the folder
 * is decided before they arrive, not after.
 *
 * Unlike the advanced dialog it has no Save: a choice is written through the ordinary config
 * patch at once and MAIN is asked to re-read it (`applySettings`), exactly the two calls that
 * dialog's Save made. *Choose folder…* is MAIN's own folder dialog, so the renderer never names
 * a path it did not type; *Open folder* opens the root MAIN resolved. While a download or an
 * install is running the control is disabled, so the root never moves under one.
 *
 * Its test ids are the advanced dialog's own (`le-storage-*`, `le-custom-path`,
 * `le-storage-current`), kept by `testid-baseline.json`; where two copies can be on one page, a
 * test scopes them by their row. The options' hints are the app's own words and take the page's
 * direction; only a typed path sits in a left-to-right `<bdi>`.
 */

interface StorageOption {
  value: LocalEnhancerStorageMode
  label: string
  hint: React.ReactNode
}

function messageOf(cause: unknown): string {
  return cause instanceof Error ? cause.message : String(cause)
}

export function LocalEnhancerStorageControl({
  title = 'Model storage location',
  showTitle = true
}: {
  title?: string
  /** False where the frame around it already names it (a Settings page row). */
  showTitle?: boolean
}): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const patch = useConfigStore((s) => s.patch)
  const status = useLocalEnhancerStore((s) => s.status)
  const applySettings = useLocalEnhancerStore((s) => s.applySettings)
  const chooseStorageFolder = useLocalEnhancerStore((s) => s.chooseStorageFolder)
  const openStorageFolder = useLocalEnhancerStore((s) => s.openStorageFolder)
  const catalog = useLocalEnhancerStore((s) => s.catalog)

  const persisted = useMemo(
    () => localEnhancerSettings(providerConfigOf(config, LOCAL_ENHANCER_PROVIDER_ID), localEnhancerCatalogIds(catalog)),
    [config, catalog]
  )
  const [draftPath, setDraftPath] = useState(persisted.customPath)
  const [writing, setWriting] = useState(false)
  const radioName = useId()
  const titleId = useId()

  // A change made elsewhere (another copy, Choose folder…, an import) shows here at once.
  useEffect(() => {
    setDraftPath(persisted.customPath)
  }, [persisted.customPath])

  // Only a running download disables the control. A write in flight does not: disabling a
  // radio or the field under the keyboard would throw the focus out of it.
  const busy = status.state === 'preparing'

  const write = async (next: { storageMode?: LocalEnhancerStorageMode; customPath?: string }): Promise<void> => {
    setWriting(true)
    try {
      await patch({ localEnhancer: next })
      await applySettings()
    } catch (cause) {
      showSnackbar(`Could not change the storage location: ${messageOf(cause)}`)
    } finally {
      setWriting(false)
    }
  }

  const commitPath = (): void => {
    if (draftPath.trim() === persisted.customPath.trim()) return
    void write({ storageMode: 'custom', customPath: draftPath })
  }

  const options: StorageOption[] = [
    {
      value: 'appdata',
      label: 'AppData (default)',
      hint: 'The per-user local app data folder.'
    },
    {
      value: 'app_dir',
      label: 'App installation folder',
      hint: 'Beside the application executable.'
    },
    {
      value: 'custom',
      label: 'Custom path',
      hint:
        persisted.customPath.length === 0 ? (
          'Enter a path below, or choose a folder'
        ) : (
          <bdi dir="ltr">{persisted.customPath}</bdi>
        )
    }
  ]

  return (
    <section
      className="lx-section lx-storage"
      aria-label={showTitle ? undefined : title}
      aria-labelledby={showTitle ? titleId : undefined}
      data-testid="le-storage"
    >
      {showTitle ? (
        <h3 id={titleId} className="gd-section-title lx-section-title">
          {title}
        </h3>
      ) : null}
      <div role="radiogroup" aria-label={title} className="lx-radios">
        {options.map((option) => (
          <Radio
            key={option.value}
            name={radioName}
            value={option.value}
            testId={`le-storage-${option.value}`}
            checked={persisted.storageMode === option.value}
            disabled={busy}
            onChange={() => {
              if (option.value !== persisted.storageMode) void write({ storageMode: option.value })
            }}
            label={
              <span className="lx-radio-text">
                <span className="lx-radio-label">{option.label}</span>
                <span className="lx-radio-hint">{option.hint}</span>
              </span>
            }
          />
        ))}
      </div>
      {persisted.storageMode === 'custom' ? (
        <label className="lx-field lx-nested">
          <span className="lx-field-label">
            <FolderOpenIcon size={16} />
            Custom path
          </span>
          <TextField
            data-testid="le-custom-path"
            dir="auto"
            value={draftPath}
            disabled={busy}
            onChange={(event) => setDraftPath(event.target.value)}
            onBlur={commitPath}
            onKeyDown={(event) => {
              if (event.key === 'Enter') {
                event.preventDefault()
                commitPath()
              }
            }}
          />
        </label>
      ) : null}
      <p className="lx-path" data-testid="le-storage-current">
        {'Current: '}
        <bdi dir="ltr">{status.storageRoot.length > 0 ? status.storageRoot : 'not resolved yet'}</bdi>
      </p>
      <div className="lx-storage-actions">
        <Button
          variant="outlined"
          size="sm"
          disabled={busy || writing}
          data-testid="le-storage-choose"
          onClick={() => {
            void chooseStorageFolder().catch((cause: unknown) =>
              showSnackbar(`The folder could not be chosen: ${messageOf(cause)}`)
            )
          }}
        >
          <FolderOpenIcon size={14} />
          Choose folder…
        </Button>
        <Button
          variant="text"
          size="sm"
          data-testid="le-storage-open"
          onClick={() => {
            void openStorageFolder().then(
              (opened) => {
                if (!opened) showSnackbar('The folder could not be opened.')
              },
              () => showSnackbar('The folder could not be opened.')
            )
          }}
        >
          Open folder
        </Button>
      </div>
      <p className="lx-hint">
        {busy
          ? 'A download is running. Finish or cancel it to change the folder.'
          : 'Built-in AI’s models and its runtime are stored here. Changing this will not move existing files — new downloads will use the new location.'}
      </p>
    </section>
  )
}
