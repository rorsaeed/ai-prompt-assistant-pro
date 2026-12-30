import { useEffect, useId, useMemo, useState } from 'react'
import {
  captionLengthMap,
  captionTypeMap,
  extraOptionsKeys,
  extraOptionsLabels
} from '../../constants'
import { useChatStore } from '../../stores/chat'
import {
  examplesForPrompt,
  promptCategories,
  typesForPrompt,
  usePromptStore
} from '../../stores/prompts'
import { Dialog } from '../ui/Dialog'
import { Button, Checkbox, Divider, FilterChip, IconButton, MagicButton, TextArea, TextField } from '../ui/controls'
import { Select } from '../ui/Select'
import { showSnackbar } from '../ui/Snackbar'
import {
  AddIcon,
  AutoFixIcon,
  BuildIcon,
  CategoryIcon,
  CloseIcon,
  FolderOpenIcon,
  LabelIcon,
  LightbulbIcon,
  PersonIcon,
  RefreshIcon,
  RenameIcon,
  SaveIcon
} from '../icons'
import { TYPE_ORDER, typeChipColor } from './type-colors'

/**
 * The hosted in a dialog as the sidebar does.
 *
 * Drawn from the kit, in one paint in every design; every
 * look is a `pbd-*` class in browser.css.
 */
export function PromptBuilderDialog({
  open,
  onClose
}: {
  open: boolean
  onClose: () => void
}): React.JSX.Element {
  return (
    <Dialog
      open={open}
      onClose={onClose}
      label="System Prompt Builder"
      maxWidth={1200}
      maxHeight={900}
      testId="prompt-builder"
    >
      <PromptBuilder onClose={onClose} />
    </Dialog>
  )
}

export function PromptBuilder({ onClose }: { onClose?: () => void }): React.JSX.Element {
  const promptState = usePromptStore()
  const isGenerating = useChatStore((s) => s.isGenerating)
  const ids = useId()

  const [systemPromptText, setSystemPromptText] = useState(promptState.currentPromptContent)
  const [promptName, setPromptName] = useState('')
  const [nameInput, setNameInput] = useState(promptState.nameForPrompt)
  const [exampleInput, setExampleInput] = useState('')
  const [saveCategory, setSaveCategory] = useState('Custom')
  const [saveTypes, setSaveTypes] = useState<string[]>([])
  const [saveExamples, setSaveExamples] = useState<string[]>([])

  // Keep the editor in sync when the provider changes externally.
  useEffect(() => {
    setSystemPromptText(promptState.currentPromptContent)
  }, [promptState.currentPromptContent])

  const allCategories = useMemo(
    () => [...new Set([...promptCategories(promptState), 'Custom'])],
    [promptState]
  )

  const customNames = [...promptState.customPromptNames]
  const customByCategory = new Map<string, string[]>()
  for (const name of customNames) {
    const category = promptState.promptCategories[name] ?? 'Custom'
    const existing = customByCategory.get(category)
    if (existing) existing.push(name)
    else customByCategory.set(category, [name])
  }
  const customCategories = [...customByCategory.keys()].sort()
  const customIndex = customCategories.indexOf('Custom')
  if (customIndex >= 0) {
    customCategories.splice(customIndex, 1)
    customCategories.push('Custom')
  }
  const currentIsCustom = promptState.customPromptNames.has(promptState.currentPromptName)

  const addExample = (): void => {
    const text = exampleInput.trim()
    if (text.length > 0 && !saveExamples.includes(text)) {
      setSaveExamples((current) => [...current, text])
      setExampleInput('')
    }
  }

  const captionTypeId = `${ids}-caption-type`
  const captionLengthId = `${ids}-caption-length`
  const customSelectId = `${ids}-custom`
  const contentId = `${ids}-content`
  const promptNameId = `${ids}-name`
  const categoryId = `${ids}-category`
  const exampleId = `${ids}-example`

  return (
    <div className="pbd-root">
      <div className="pbd-head">
        <span className="pbd-head-icon" aria-hidden="true">
          <BuildIcon size={18} />
        </span>
        <div className="pbd-head-text">
          <h2 className="pbd-title">System Prompt Builder</h2>
          <p className="pbd-subtitle">Configure caption type, length, and extra options</p>
        </div>
        <Button
          variant="tonal"
          data-testid="builder-reset"
          onClick={() => {
            promptState.resetPromptBuilder()
            setNameInput('')
          }}
        >
          <RefreshIcon size={16} />
          Reset
        </Button>
        {onClose !== undefined ? (
          <IconButton label="Close" onClick={onClose}>
            <CloseIcon size={18} />
          </IconButton>
        ) : null}
      </div>

      <div className="pbd-body">
        {/* Builder column */}
        <div className="pbd-column" data-column="builder">
          <Card>
            <div className="pbd-field">
              <label className="pbd-label" htmlFor={captionTypeId}>
                Caption Type
              </label>
              <Select
                id={captionTypeId}
                data-testid="builder-caption-type"
                value={promptState.captionType}
                onValueChange={(type) => promptState.setCaptionType(type)}
                options={Object.keys(captionTypeMap).map((type) => ({ value: type, label: type }))}
              />
            </div>

            <div className="pbd-field">
              <label className="pbd-label" htmlFor={captionLengthId}>
                Caption Length
              </label>
              <Select
                id={captionLengthId}
                data-testid="builder-caption-length"
                value={promptState.captionLength}
                onValueChange={(length) => promptState.setCaptionLength(length)}
                options={Object.keys(captionLengthMap).map((length) => ({ value: length, label: length }))}
              />
            </div>

            <div className="pbd-field" role="group" aria-labelledby={`${ids}-extra`}>
              <span className="pbd-label" id={`${ids}-extra`}>
                Extra Options
              </span>
              <div className="pbd-checks">
                {extraOptionsKeys.map((key) => (
                  <Checkbox
                    key={key}
                    checked={promptState.extraOptions[key] === true}
                    onChange={(next) => promptState.setExtraOption(key, next)}
                    label={extraOptionsLabels[key] ?? key}
                  />
                ))}
              </div>
              {promptState.extraOptions['NAME_OPTION'] === true ? (
                <TextField
                  leading={<PersonIcon size={16} />}
                  data-testid="builder-name-for-prompt"
                  aria-label="Name for people in image"
                  dir="auto"
                  placeholder="Name for people in image"
                  value={nameInput}
                  onChange={(event) => {
                    setNameInput(event.target.value)
                    promptState.setNameForPrompt(event.target.value)
                  }}
                />
              ) : null}
            </div>

            <div className="pbd-actions" data-align="start">
              <MagicButton
                data-testid="builder-generate"
                onClick={() => {
                  const result = promptState.buildPromptFromOptions()
                  setSystemPromptText(result)
                  showSnackbar('Prompt generated and applied!')
                }}
              >
                <AutoFixIcon size={16} />
                Generate &amp; Apply
              </MagicButton>
            </div>
          </Card>
        </div>

        <Divider orientation="vertical" />

        {/* Selector / editor / save column */}
        <div className="pbd-column" data-column="library">
          <Card title="Custom Prompts" icon={<FolderOpenIcon size={16} />}>
            {customNames.length === 0 ? (
              <p className="pbd-help">
                No custom prompts saved yet. Use the Save section below to create one.
              </p>
            ) : (
              <Select
                id={customSelectId}
                aria-label="Custom Prompts"
                data-testid="builder-custom-select"
                value={currentIsCustom ? promptState.currentPromptName : ''}
                onValueChange={(value) => {
                  if (value === '__new__') {
                    setSystemPromptText('')
                    promptState.updatePromptContent('')
                    setSaveTypes([])
                    setSaveExamples([])
                    setPromptName('')
                  } else if (value.length > 0) {
                    void promptState.selectPrompt(value)
                    setSaveTypes([...typesForPrompt(promptState, value)])
                    setSaveExamples([...examplesForPrompt(promptState, value)])
                    setPromptName(value)
                  }
                }}
                placeholder="Select Custom Prompt"
                searchPlaceholder="Search custom prompts…"
                options={[
                  ...customCategories.flatMap((category) =>
                    (customByCategory.get(category) ?? []).map((name) => ({ value: name, label: name, group: category }))
                  ),
                  { value: '__new__', label: '— New Custom Prompt —' }
                ]}
              />
            )}
          </Card>

          <Card title="Prompt Content" icon={<RenameIcon size={16} />}>
            <div className="pbd-field">
              <TextArea
                id={contentId}
                aria-label="Prompt Content"
                data-testid="builder-content"
                autoGrow={false}
                rows={10}
                readOnly={isGenerating}
                placeholder="Enter or generate a system prompt..."
                value={systemPromptText}
                onChange={(event) => {
                  setSystemPromptText(event.target.value)
                  promptState.updatePromptContent(event.target.value)
                }}
              />
              <p className="pbd-help">
                {promptState.currentPromptName.length > 0
                  ? `Active: ${promptState.currentPromptName}`
                  : 'No prompt selected'}
              </p>
            </div>
          </Card>

          <Card title="Save Prompt" icon={<SaveIcon size={16} />}>
            <div className="pbd-row">
              <div className="pbd-field" data-grow="3">
                <label className="pbd-label" htmlFor={promptNameId}>
                  <LabelIcon size={14} />
                  Prompt Name
                </label>
                <TextField
                  id={promptNameId}
                  data-testid="builder-prompt-name"
                  dir="auto"
                  value={promptName}
                  onChange={(event) => setPromptName(event.target.value)}
                />
              </div>
              <div className="pbd-field" data-grow="2">
                <label className="pbd-label" htmlFor={categoryId}>
                  <CategoryIcon size={14} />
                  Category
                </label>
                <Select
                  id={categoryId}
                  data-testid="builder-category"
                  value={saveCategory}
                  onValueChange={setSaveCategory}
                  options={allCategories.map((category) => ({ value: category, label: category }))}
                />
              </div>
            </div>

            <div className="pbd-field" role="group" aria-labelledby={`${ids}-types`}>
              <span className="pbd-label" id={`${ids}-types`}>
                <LabelIcon size={14} />
                I/O Types <span className="pbd-optional">(optional)</span>
              </span>
              <div className="pbd-chips">
                {TYPE_ORDER.map((type) => (
                  <FilterChip
                    key={type}
                    testId={`builder-type-${type}`}
                    label={type}
                    accent={typeChipColor(type)}
                    selected={saveTypes.includes(type)}
                    onToggle={(next) =>
                      setSaveTypes((current) =>
                        next ? [...current, type] : current.filter((t) => t !== type)
                      )
                    }
                  />
                ))}
              </div>
            </div>

            <div className="pbd-field">
              <label className="pbd-label" htmlFor={exampleId}>
                <LightbulbIcon size={14} />
                Example Prompts <span className="pbd-optional">(optional)</span>
              </label>
              <div className="pbd-example-input">
                <TextField
                  id={exampleId}
                  data-testid="builder-example-input"
                  dir="auto"
                  placeholder="Add an example user prompt…"
                  value={exampleInput}
                  onChange={(event) => setExampleInput(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter') {
                      event.preventDefault()
                      addExample()
                    }
                  }}
                />
                <IconButton label="Add example" onClick={addExample}>
                  <AddIcon size={18} className="pbd-add-glyph" />
                </IconButton>
              </div>
              {saveExamples.length > 0 ? (
                <ul className="pbd-examples">
                  {saveExamples.map((example, index) => (
                    <li key={example} className="pbd-example">
                      <span className="pbd-example-text" dir="auto">
                        {example}
                      </span>
                      <IconButton
                        label="Remove"
                        size="sm"
                        onClick={() =>
                          setSaveExamples((current) => current.filter((_, i) => i !== index))
                        }
                      >
                        <CloseIcon size={14} />
                      </IconButton>
                    </li>
                  ))}
                </ul>
              ) : null}
            </div>

            <div className="pbd-actions">
              <Button
                variant="primary"
                data-testid="builder-save"
                onClick={() => {
                  if (promptName.length === 0) return
                  void promptState.saveCustomPrompt(promptName, promptState.currentPromptContent, {
                    category: saveCategory,
                    types: [...saveTypes],
                    examples: [...saveExamples]
                  })
                  setPromptName('')
                  showSnackbar('Prompt saved!')
                }}
              >
                <SaveIcon size={16} />
                Save
              </Button>
            </div>
          </Card>
        </div>
      </div>
    </div>
  )
}

/**
 * A builder card. With a `title` it has a head: an eyebrow over the content (browser.css).
 */
function Card({
  title,
  icon,
  children
}: {
  title?: string
  icon?: React.ReactNode
  children: React.ReactNode
}): React.JSX.Element {
  return (
    <section className="pbd-card">
      {title !== undefined ? (
        <div className="pbd-card-head">
          {icon !== undefined ? (
            <span className="pbd-card-head-glyph" aria-hidden="true">
              {icon}
            </span>
          ) : null}
          <h3 className="pbd-card-head-text">{title}</h3>
        </div>
      ) : null}
      <div className="pbd-card-body">{children}</div>
    </section>
  )
}
