import { useId, useState } from 'react'
import type { LocalEnhancerOwnFileState } from '@shared/ipc'
import { LOCAL_ENHANCER_NOT_CHECKED_HINT } from '@shared/local-enhancer-own-files'
import { CheckCircleIcon } from '../icons'
import { Button } from '../ui/controls'
import { Badge } from '../ui/feedback'
import {
  localEnhancerOwnCapabilityLabels,
  localEnhancerOwnFacts,
  localEnhancerOwnFileBadge,
  localEnhancerOwnFileLine,
  localEnhancerOwnFileWhere
} from './local-enhancer-own-file-list'
import { chooseThisModel, type ModelListChoice } from './use-this-model'

/**
 * One GGUF file of the user's, as the model window shows it: what its header says it can do (and, once
 * loaded, what the server confirmed), a *Not checked* badge, and *Use this model*. There is no Delete: the app never
 * deletes, moves or changes a file of the user's. Its names are plain text, each isolated from the app's words around it.
 */
export function OwnFileCard({
  file,
  chosen,
  onUse,
  onChoose
}: {
  file: LocalEnhancerOwnFileState
  chosen: boolean
} & ModelListChoice): React.JSX.Element {
  const [using, setUsing] = useState(false)
  const nameId = useId()
  const hintId = useId()
  const badge = localEnhancerOwnFileBadge(file)
  const capabilities = localEnhancerOwnCapabilityLabels(file)
  const statusLine = localEnhancerOwnFileLine(file)

  const use = async (): Promise<void> => {
    setUsing(true)
    try {
      await chooseThisModel(file.id, file.name, { onUse, onChoose })
    } finally {
      setUsing(false)
    }
  }

  return (
    <li
      className="lem-row"
      data-testid={`local-enhancer-own-file-${file.id}`}
      data-chosen={chosen ? 'true' : 'false'}
      aria-labelledby={nameId}
      aria-describedby={hintId}
    >
      <div className="lem-row-head">
        <span className="lem-name" id={nameId} dir="auto">
          {file.name}
        </span>
        {chosen ? (
          <Badge tone="success" testId={`local-enhancer-own-chosen-${file.id}`}>
            Chosen
          </Badge>
        ) : null}
        {badge !== null ? <Badge tone={badge.tone}>{badge.label}</Badge> : null}
        <Badge tone="neutral" testId={`local-enhancer-own-not-checked-${file.id}`}>
          Not checked
        </Badge>
      </div>
      <p className="lem-description lem-own-file-name">
        <bdi>{file.fileName}</bdi> · {localEnhancerOwnFileWhere(file)}
      </p>
      <p className="lem-hint" id={hintId}>
        {LOCAL_ENHANCER_NOT_CHECKED_HINT}
      </p>
      <ul className="lem-facts" aria-label={`About ${file.name}`}>
        {localEnhancerOwnFacts(file).map((fact) => (
          <li key={fact}>{fact}</li>
        ))}
        {capabilities.map((label) => (
          <li key={label} className="lem-capability">
            {label}
          </li>
        ))}
        {capabilities.length === 0 ? <li className="lem-capability">Text only</li> : null}
      </ul>
      {statusLine !== null ? (
        <p className="lem-note" data-testid={`local-enhancer-own-file-line-${file.id}`}>
          {statusLine}
        </p>
      ) : null}
      {chosen || onChoose === null ? null : (
        <div className="lem-actions">
          <Button
            variant="primary"
            size="sm"
            // Busy, not `disabled`: that would drop the focus of the one who pressed it.
            aria-busy={using}
            data-main="use"
            data-testid={`local-enhancer-own-use-${file.id}`}
            aria-label={`Use ${file.name}`}
            onClick={() => {
              if (!using) void use()
            }}
          >
            <CheckCircleIcon size={14} />
            Use this model
          </Button>
        </div>
      )}
    </li>
  )
}
