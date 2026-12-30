import { useId, useState } from 'react'
import { LOCAL_ENHANCER_LABEL } from '@shared/config'
import type { LocalEnhancerModelList } from '@shared/ipc'
import { formatStorageBytes } from '@shared/storage-bytes'
import { useLocalEnhancerStore } from '../../stores/local-enhancer'
import { PsychologyIcon } from '../icons'

import { Button } from '../ui/controls'
import { Spinner } from '../ui/feedback'
import { showSnackbar } from '../ui/Snackbar'
import { LOCAL_ENHANCER_HUB_CHECKED_HINT } from './local-enhancer-hub-list'
import { LocalEnhancerOwnFiles } from './LocalEnhancerOwnFiles'
import { LocalEnhancerStorageControl } from './LocalEnhancerStorageControl'
import { unfinishedInOrder, type TextModel } from './text-model-library'
import { TextModelCard } from './TextModelCard'
import type { ModelListChoice } from './use-this-model'

import '../model-window/model-window.css'
import './local-enhancer-models.css'

/**
 * *On this computer* in Built-in AI · Text's model window: the drive with what the models take of it, what
 * downloads or stopped halfway, every model whose files are here (the largest first, to make room), the user's own files
 * with the folders they are read from, where the models are kept, and the engine. A model is its card (`TextModelCard`),
 * as on its page.
 */
export function TextModelsOnComputer({
  models,
  view,
  chosen,
  onUse,
  onChoose,
  onBrowse,
  notice
}: {
  models: readonly TextModel[]
  view: LocalEnhancerModelList
  chosen: ReadonlySet<string>
  /** To the list, to choose a model to download. */
  onBrowse: () => void
  /** The engine is missing, downloads wait. */
  notice: React.ReactNode
} & ModelListChoice): React.JSX.Element {
  const unfinished = unfinishedInOrder(models.filter((model) => model.place === 'unfinished'), view)
  const here = models.filter((model) => model.place === 'here' && model.source !== 'own').sort((a, b) => b.bytes - a.bytes)
  const choice = { view, chosen, onUse, onChoose }
  return (
    <div className="slib-computer" data-testid="local-enhancer-models-computer">
      <div className="slib-computer-groups lem-computer-groups">
        {notice}
        <TextModelSpace view={view} />
        {unfinished.length === 0 ? null : (
          <Group title="Downloads not finished" count={unfinished.length} testId="downloads">
            <Cards models={unfinished} {...choice} />
          </Group>
        )}
        <Group title={`Models ${LOCAL_ENHANCER_LABEL} downloaded`} count={here.length} testId="here">
          {here.length === 0 ? (
            <div className="lem-computer-none">
              <p className="lem-note">None yet. Download a model once, and it runs on this computer from then on, with no internet.</p>
              <Button variant="tonal" size="sm" data-testid="local-enhancer-models-computer-browse" onClick={onBrowse}>
                Choose a model
              </Button>
            </div>
          ) : (
            <>
              {here.some((model) => model.source === 'hub') ? <p className="lem-hint">From Hugging Face: {LOCAL_ENHANCER_HUB_CHECKED_HINT}</p> : null}
              <Cards models={here} {...choice} />
            </>
          )}
        </Group>
        <div className="slib-computer-group">
          <LocalEnhancerOwnFiles own={view.own} chosen={chosen} onUse={onUse} onChoose={onChoose} />
        </div>
        <Group title="Where the models are kept" testId="storage">
          <LocalEnhancerStorageControl showTitle={false} title="Where the models are kept" />
        </Group>
        <Group title="Engine" testId="engine">
          <EngineState />
        </Group>
      </div>
    </div>
  )
}

/** The free room of the models' drive. */
export function TextModelSpace({ view }: { view: LocalEnhancerModelList | null }): React.JSX.Element {
  return (
    <p className="lem-note" data-testid="local-enhancer-models-space">
      {view === null
        ? 'Downloads come from Hugging Face, and the app checks each one before it is used.'
        : view.freeBytes === null
          ? 'The free space of the models’ drive could not be read.'
          : `${formatStorageBytes(view.freeBytes)} free on the models’ drive. Every download is checked before it is used.`}
    </p>
  )
}

function Group({
  title,
  count,
  action,
  testId,
  children
}: {
  title: string
  count?: number
  /** Beside the title, at the end of its line. */
  action?: React.ReactNode
  testId: string
  children: React.ReactNode
}): React.JSX.Element {
  const headingId = useId()
  const heading = (
    <h3 className="lem-group-title" id={headingId}>
      {title}
      {count === undefined ? null : <span className="lem-group-count">{count}</span>}
    </h3>
  )
  return (
    <section className="slib-computer-group" aria-labelledby={headingId} data-testid={`local-enhancer-models-computer-${testId}`}>
      {action === undefined ? (
        heading
      ) : (
        <div className="lem-group-head">
          {heading}
          {action}
        </div>
      )}
      {children}
    </section>
  )
}

function Cards({
  models,
  ...rest
}: { models: readonly TextModel[]; view: LocalEnhancerModelList; chosen: ReadonlySet<string> } & ModelListChoice): React.JSX.Element {
  return (
    <ul className="lem-list">
      {models.map((model) => (
        <TextModelCard key={model.id} model={model} {...rest} />
      ))}
    </ul>
  )
}

/** llama.cpp: whether it is here, what it is doing, and *Unload model*, without which a model in use cannot be deleted. */
function EngineState(): React.JSX.Element {
  const status = useLocalEnhancerStore((s) => s.status)
  const installState = useLocalEnhancerStore((s) => s.installState)
  const [unloading, setUnloading] = useState(false)
  const build = installState?.llamaBuild ?? status.llamaBuild
  const unload = async (): Promise<void> => {
    setUnloading(true)
    try {
      await useLocalEnhancerStore.getState().unload()
    } catch (cause) {
      showSnackbar(`The model could not be unloaded: ${cause instanceof Error ? cause.message : String(cause)}`)
    } finally {
      setUnloading(false)
    }
  }
  return (
    <div className="lem-toolbar">
      <div className="lem-toolbar-text">
        <p className="lem-note" data-testid="local-enhancer-models-engine">
          {installState === null
            ? 'llama.cpp runs these models.'
            : installState.llamaCppInstalled
              ? `llama.cpp ${build} runs these models, and is installed.`
              : `llama.cpp ${build} runs these models. It is not installed yet.`}
        </p>
        <p className="lem-note" role="status" data-testid="local-enhancer-models-engine-status">
          {status.statusText}
        </p>
      </div>
      {/* By the model held, not by `running`: a cancelled install of another build leaves it in memory. */}
      {status.loadedModelId !== null && status.state !== 'preparing' ? (
        <Button
          variant="outlined"
          size="sm"
          // Not `disabled`, which would drop the focus; once the model is unloaded the window takes it.
          aria-busy={unloading}
          data-testid="local-enhancer-models-unload"
          onClick={() => {
            if (!unloading) void unload()
          }}
        >
          {unloading ? <Spinner size={14} /> : <PsychologyIcon size={14} />}
          Unload model
        </Button>
      ) : null}
    </div>
  )
}
