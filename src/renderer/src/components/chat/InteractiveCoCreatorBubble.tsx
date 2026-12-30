import { createContext, useContext, useEffect, useMemo, useState } from 'react'

import { currentProvider, selectedModels, useConfigStore } from '../../stores/config'

import {
  DangerButton,
  FilledButton,
  FilterChip,
  IconButton,
  MagicButton,
  OutlinedButton,
  TextArea,
  TextButton,
  TextField
} from '../ui/controls'
import { Badge } from '../ui/feedback'
import { AutoFixIcon, CheckBoxBlankIcon, CheckBoxIcon, PsychologyIcon, SendIcon } from '../icons'

/**
 * Renders the belief graph the analyzer produced, lets the user edit attributes,
 * disable entities and answer clarifications, then sends the accumulated edits
 * back through the main-side refine pipeline.
 *
 * Drawn as a card (`chat/thread.css` `.chat-cocreator`), Signal's in every design:
 * an accent ring on the raised surface. Refine Prompt is
 * the magic role (composer.md §4). Every control the original has is here.
 */

/** What a bubble's user has edited and the prompt Refine returned, kept while it is unmounted. */
interface CoCreatorDraft {
  editedAttributes: Record<string, string>
  disabledEntities: Record<string, boolean>
  clarificationAnswers: Record<string, string>
  customInputs: Record<string, string>
  refinedPrompt: string | null
}

const CoCreatorDrafts = createContext<Map<string, CoCreatorDraft> | null>(null)

/**
 * Keeps each bubble's edits, by message id, for as long as the Chat page is mounted: the page's
 * mode toggle unmounts the prompt writer, and switching mode must not lose the
 * co-creator's typed answers or its refined prompt.
 */
export function CoCreatorDraftScope({ children }: { children: React.ReactNode }): React.JSX.Element {
  const [drafts] = useState(() => new Map<string, CoCreatorDraft>())
  return <CoCreatorDrafts.Provider value={drafts}>{children}</CoCreatorDrafts.Provider>
}

interface BeliefCandidate {
  name: string
}

interface BeliefAttribute {
  name: string
  presenceInPrompt: boolean
  value: BeliefCandidate[]
}

interface BeliefEntity {
  name: string
  presenceInPrompt: boolean
  description: string
  attributes: BeliefAttribute[]
}

interface Clarification {
  question: string
  options: string[]
}

function candidatesOf(raw: unknown): BeliefCandidate[] {
  if (!Array.isArray(raw)) return []
  return raw
    .map((v) => {
      if (typeof v === 'string') return { name: v }
      if (typeof v === 'object' && v !== null) {
        const record = v as Record<string, unknown>
        const name = record['name'] ?? record['value']
        // Only a real string counts. `String(name)` would turn a nested object
        // into the literal "[object Object]" and the `length > 0` filter below
        // would then let it through as a candidate.
        return { name: typeof name === 'string' ? name : '' }
      }
      return { name: '' }
    })
    .filter((c) => c.name.length > 0)
}

export function parseBeliefGraph(raw: Record<string, unknown>): BeliefEntity[] {
  const entities = raw['entities']
  if (!Array.isArray(entities)) return []
  return entities.map((e) => {
    const record = (typeof e === 'object' && e !== null ? e : {}) as Record<string, unknown>
    const attributes = Array.isArray(record['attributes']) ? record['attributes'] : []
    return {
      name: typeof record['name'] === 'string' ? record['name'] : '',
      presenceInPrompt: record['presence_in_prompt'] === true,
      description: typeof record['description'] === 'string' ? record['description'] : '',
      attributes: attributes.map((a) => {
        const attr = (typeof a === 'object' && a !== null ? a : {}) as Record<string, unknown>
        return {
          name: typeof attr['name'] === 'string' ? attr['name'] : '',
          presenceInPrompt: attr['presence_in_prompt'] === true,
          value: candidatesOf(attr['value'])
        }
      })
    }
  })
}

export function parseClarifications(raw: Record<string, unknown>[]): Clarification[] {
  return raw.map((c) => ({
    question: typeof c['question'] === 'string' ? c['question'] : '',
    options: Array.isArray(c['options']) ? c['options'].map(String) : []
  }))
}

export function InteractiveCoCreatorBubble({
  draftKey,
  beliefGraphData,
  clarificationsData,
  originalPrompt,
  model,
  onRefinedAndSent,
  onRefinedAndPopulated
}: {
  /** The message's id, which keeps its edits across an unmount. */
  draftKey: string
  beliefGraphData: Record<string, unknown>
  clarificationsData: Record<string, unknown>[]
  originalPrompt: string
  model: string
  onRefinedAndSent: (prompt: string) => void
  onRefinedAndPopulated: (prompt: string) => void
}): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const entities = useMemo(() => parseBeliefGraph(beliefGraphData), [beliefGraphData])
  const clarifications = useMemo(
    () => parseClarifications(clarificationsData),
    [clarificationsData]
  )

  const drafts = useContext(CoCreatorDrafts)
  const [saved] = useState(() => drafts?.get(draftKey))
  /** Key is `entity:attribute`. */
  const [editedAttributes, setEditedAttributes] = useState<Record<string, string>>(saved?.editedAttributes ?? {})
  const [disabledEntities, setDisabledEntities] = useState<Record<string, boolean>>(saved?.disabledEntities ?? {})
  const [clarificationAnswers, setClarificationAnswers] = useState<Record<string, string>>(
    saved?.clarificationAnswers ?? {}
  )
  const [customInputs, setCustomInputs] = useState<Record<string, string>>(saved?.customInputs ?? {})
  const [isRefining, setIsRefining] = useState(false)
  const [refinedPrompt, setRefinedPrompt] = useState<string | null>(saved?.refinedPrompt ?? null)
  useEffect(() => {
    drafts?.set(draftKey, { editedAttributes, disabledEntities, clarificationAnswers, customInputs, refinedPrompt })
  }, [drafts, draftKey, editedAttributes, disabledEntities, clarificationAnswers, customInputs, refinedPrompt])
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  const totalPendingChanges =
    Object.keys(editedAttributes).length +
    Object.keys(disabledEntities).length +
    Object.keys(clarificationAnswers).length

  const clearChanges = (): void => {
    setEditedAttributes({})
    setDisabledEntities({})
    setClarificationAnswers({})
    setCustomInputs({})
    setRefinedPrompt(null)
    setErrorMessage(null)
  }

  const refinePrompt = async (): Promise<void> => {
    const provider = currentProvider(config)
    setIsRefining(true)
    setErrorMessage(null)
    try {
      const qa = Object.entries(clarificationAnswers)
        .filter(([, answer]) => answer.trim().length > 0)
        .map(([question, answer]) => ({ question, answer }))

      const graphUpdates: Record<string, unknown>[] = []
      for (const [entityName, disabled] of Object.entries(disabledEntities)) {
        graphUpdates.push({
          type: 'attribute',
          entity: entityName,
          attribute: 'existence',
          value: disabled ? 'false' : 'true'
        })
      }
      for (const [key, value] of Object.entries(editedAttributes)) {
        const parts = key.split(':')
        if (parts.length === 2) {
          graphUpdates.push({
            type: 'attribute',
            entity: parts[0],
            attribute: parts[1],
            value
          })
        }
      }

      const activeModel =
        model.length > 0
          ? model
          : (selectedModels(useConfigStore.getState().config, provider)[0] ?? '')

      const result = await window.api.providers.runPipeline({
        kind: 'coCreatorRefine',
        runId: crypto.randomUUID(),
        provider,
        model: activeModel,
        originalPrompt,
        clarifications: qa,
        graphUpdates
      })
      if (result.kind === 'coCreatorRefine') setRefinedPrompt(result.prompt)
    } catch (cause) {
      setErrorMessage(cause instanceof Error ? cause.message : String(cause))
    } finally {
      setIsRefining(false)
    }
  }

  const header = (
    <div className="chat-cocreator-head">
      <span className="chat-cocreator-glyph" aria-hidden="true">
        <PsychologyIcon size={16} />
      </span>
      <h4 className="chat-cocreator-title">Interactive Prompt Co-Creator</h4>
    </div>
  )

  if (refinedPrompt !== null) {
    return (
      <div className="chat-cocreator" data-testid="co-creator-refined">
        {header}
        <TextArea
          rows={8}
          autoGrow={false}
          dir="auto"
          aria-label="Refined prompt"
          value={refinedPrompt}
          onChange={(event) => setRefinedPrompt(event.target.value)}
          className="chat-cocreator-refined"
        />
        <div className="chat-cocreator-foot">
          <TextButton size="sm" onClick={() => setRefinedPrompt(null)}>
            Back to edits
          </TextButton>
          <span className="flex-1" />
          <OutlinedButton size="sm" onClick={() => onRefinedAndPopulated(refinedPrompt)}>
            Use as Input
          </OutlinedButton>
          <FilledButton
            size="sm"
            data-testid="co-creator-accept-send"
            onClick={() => onRefinedAndSent(refinedPrompt)}
          >
            <SendIcon size={16} />
            Accept &amp; Send
          </FilledButton>
        </div>
      </div>
    )
  }

  return (
    <div className="chat-cocreator" data-testid="co-creator-bubble">
      {header}

      {entities.length > 0 ? (
        <section className="chat-cocreator-section" aria-label="Entities and attributes">
          <h5 className="chat-cocreator-eyebrow">Entities &amp; Attributes</h5>
          {entities.map((entity) => {
            const isDisabled = disabledEntities[entity.name] === true
            return (
              <div key={entity.name} className="chat-cc-card" data-disabled={isDisabled ? 'true' : undefined}>
                <div className="chat-cc-row">
                  <IconButton
                    label={isDisabled ? `Include ${entity.name}` : `Exclude ${entity.name}`}
                    size="sm"
                    className="chat-cc-toggle"
                    data-on={isDisabled ? undefined : 'true'}
                    onClick={() =>
                      setDisabledEntities((current) => {
                        const next = { ...current }
                        if (isDisabled) delete next[entity.name]
                        else next[entity.name] = true
                        return next
                      })
                    }
                  >
                    {isDisabled ? <CheckBoxBlankIcon size={16} /> : <CheckBoxIcon size={16} />}
                  </IconButton>
                  <span className="chat-cc-name" dir="auto">
                    {entity.name}
                  </span>
                  <Badge tone={entity.presenceInPrompt ? 'accent' : 'neutral'}>
                    {entity.presenceInPrompt ? 'Explicit' : 'Inferred'}
                  </Badge>
                </div>
                {entity.description.length > 0 ? (
                  <p className="chat-cc-desc" dir="auto" title={entity.description}>
                    {entity.description}
                  </p>
                ) : null}
                {!isDisabled
                  ? entity.attributes.map((attr) => {
                      const key = `${entity.name}:${attr.name}`
                      const selectedValue =
                        editedAttributes[key] ??
                        (attr.value.length > 0 ? attr.value[0]!.name : 'unspecified')
                      return (
                        <div key={key} className="chat-cc-attr">
                          <span className="chat-cc-attr-name" dir="auto">
                            {attr.name}
                          </span>
                          {attr.value.map((candidate) => (
                            <FilterChip
                              key={candidate.name}
                              label={<span dir="auto">{candidate.name}</span>}
                              selected={selectedValue === candidate.name}
                              onToggle={(next) =>
                                setEditedAttributes((current) => {
                                  const updated = { ...current }
                                  if (next) updated[key] = candidate.name
                                  else delete updated[key]
                                  return updated
                                })
                              }
                            />
                          ))}
                        </div>
                      )
                    })
                  : null}
              </div>
            )
          })}
        </section>
      ) : null}

      {clarifications.length > 0 ? (
        <section className="chat-cocreator-section" aria-label="Clarifying questions">
          <h5 className="chat-cocreator-eyebrow">Clarifying Questions</h5>
          {clarifications.map((clar) => {
            const selectedAnswer = clarificationAnswers[clar.question]
            const setAnswer = (value: string | null): void =>
              setClarificationAnswers((current) => {
                const next = { ...current }
                if (value === null) delete next[clar.question]
                else next[clar.question] = value
                return next
              })
            return (
              <div key={clar.question} className="chat-cc-card">
                <p className="chat-cc-question" dir="auto">
                  {clar.question}
                </p>
                <div className="chat-cc-options">
                  {[...clar.options, '[NOT RELEVANT]', '[YOU DECIDE]'].map((option) => (
                    <FilterChip
                      key={option}
                      label={<span dir="auto">{option}</span>}
                      selected={selectedAnswer === option}
                      onToggle={(next) => {
                        setAnswer(next ? option : null)
                        if (next) {
                          setCustomInputs((current) => ({ ...current, [clar.question]: '' }))
                        }
                      }}
                    />
                  ))}
                </div>
                <TextField
                  className="chat-cc-answer"
                  dir="auto"
                  aria-label={`Your own answer: ${clar.question}`}
                  placeholder="Or type your own answer…"
                  value={customInputs[clar.question] ?? ''}
                  onChange={(event) => {
                    const value = event.target.value
                    setCustomInputs((current) => ({ ...current, [clar.question]: value }))
                    setAnswer(value.length === 0 ? null : value)
                  }}
                />
              </div>
            )
          })}
        </section>
      ) : null}

      {errorMessage !== null ? (
        <p className="chat-cocreator-error" role="alert" dir="auto">
          {errorMessage}
        </p>
      ) : null}

      <div className="chat-cocreator-foot">
        {totalPendingChanges > 0 ? (
          <>
            <span className="chat-cocreator-pending">{totalPendingChanges} pending changes</span>
            <span className="flex-1" />
            <DangerButton size="sm" disabled={isRefining} onClick={clearChanges}>
              Cancel
            </DangerButton>
          </>
        ) : (
          <span className="flex-1" />
        )}
        <MagicButton
          size="sm"
          data-testid="co-creator-refine"
          disabled={isRefining}
          onClick={() => void refinePrompt()}
        >
          <AutoFixIcon size={16} />
          {isRefining ? 'Refining...' : 'Refine Prompt'}
        </MagicButton>
      </div>
    </div>
  )
}
