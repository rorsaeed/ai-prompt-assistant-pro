import type { LocalEnhancerModelList } from '@shared/ipc'
import { HubDownloadCard } from './HubDownloadCard'
import { LocalEnhancerModelCard } from './LocalEnhancerModelCard'
import { OwnFileCard } from './OwnFileCard'
import type { TextModel } from './text-model-library'
import type { ModelListChoice } from './use-this-model'

/**
 * One text model's card, whichever kind it is: the page beside the window's list, and a row of *On this
 * computer*. The one place a model is downloaded, stopped, deleted and chosen. Drawn inside a `lem-list`, with the
 * model's id as its key: a question it asks (*Delete*) belongs to that model alone.
 */
export function TextModelCard({
  model,
  view,
  chosen,
  onUse,
  onChoose
}: { model: TextModel; view: LocalEnhancerModelList; chosen: ReadonlySet<string> } & ModelListChoice): React.JSX.Element {
  const choice = { chosen: chosen.has(model.id), onUse, onChoose }
  switch (model.source) {
    case 'app':
      return <LocalEnhancerModelCard model={model.model} entry={model.entry} view={view} {...choice} />
    case 'hub':
      return <HubDownloadCard download={model.download} file={model.file} view={view} {...choice} />
    case 'own':
      return <OwnFileCard file={model.file} {...choice} />
  }
}
