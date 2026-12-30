import { useMemo, useState, type CSSProperties } from 'react'
import * as data from '../../prompt-director-data'
import { Dialog, DialogActions, DialogBody, DialogTitle } from '../ui/Dialog'
import { IconButton, MagicButton, TextArea, TextButton, TonalButton } from '../ui/controls'
import { Select } from '../ui/Select'
import { AutoFixIcon, CloseIcon, RefreshIcon } from '../icons'

/**
 * Resolves to the assembled prompt string when "GENERATE PROMPT" is pressed, or
 * null on dismiss. Selection order and the `', '` join are load-bearing — they
 * are what the composer appends to whatever the user already typed.
 *
 * The kit's dialog (900px) with its head, body and footer. Every field is a
 * labelled kit select in a section grid (two or three columns, one when the dialog is
 * narrow), the subject is the kit's text area, and the live preview sits in a sunken well.
 * Generate rewrites the prompt, so it is the kit's magic button: Workbench's gradient glyph
 * and magic text, Signal's accent emphasis. The video block keeps its warning edge, now the
 * warning status tokens.
 */

type Selections = Record<string, string | undefined>

const SUBJECT_ID = 'prompt-director-subject'
const PREVIEW_LABEL_ID = 'prompt-director-preview-label'

export function PromptDirectorDialog({
  open,
  onClose,
  onGenerate
}: {
  open: boolean
  onClose: () => void
  onGenerate: (prompt: string) => void
}): React.JSX.Element {
  const [subject, setSubject] = useState('')
  const [selectedModel, setSelectedModel] = useState<string | null>(null)
  const [selections, setSelections] = useState<Selections>({})
  const [videoMovement, setVideoMovement] = useState<string | undefined>(undefined)
  const [videoPacing, setVideoPacing] = useState<string | undefined>(undefined)
  const [videoRelation, setVideoRelation] = useState<string | undefined>(undefined)

  const currentModel = selectedModel === null ? null : (data.models[selectedModel] ?? null)
  const activeGroups = currentModel?.groups ?? []
  const groupVisible = (id: string): boolean => activeGroups.includes(id)

  const set = (key: string, value: string): void =>
    setSelections((current) => ({ ...current, [key]: value.length === 0 ? undefined : value }))

  const randomize = (): void => {
    const pick = (list: readonly string[]): string =>
      list[Math.floor(Math.random() * list.length)]!
    const next: Selections = { ...selections }
    if (groupVisible('group-style')) {
      next['style'] = pick(data.styles)
      next['look'] = pick(data.looks)
      next['color'] = pick(data.colorPalettes)
      next['texture'] = pick(data.textures)
    }
    if (groupVisible('group-env')) {
      next['env'] = pick(data.environments)
      next['weather'] = pick(data.moods)
    }
    if (groupVisible('group-camera')) {
      next['body'] = pick(data.cameras)
      next['focal'] = pick(data.focalLengths)
      next['format'] = pick(data.filmFormats)
      next['lens'] = pick(data.lenses)
      next['aperture'] = pick(data.apertures)
    }
    if (groupVisible('group-angles')) {
      next['shot'] = pick(data.shots)
      next['angle'] = pick(data.angles)
    }
    if (groupVisible('group-lighting')) {
      next['light'] = pick(data.lights)
      next['mood'] = pick(data.moods)
    }
    setSelections(next)
    if (groupVisible('video-group')) {
      setVideoRelation(pick(data.motionRelationships))
      if (currentModel?.moves != null && currentModel.moves.length > 0) {
        setVideoMovement(pick(currentModel.moves))
      }
      if (currentModel?.pace != null && currentModel.pace.length > 0) {
        setVideoPacing(pick(currentModel.pace))
      }
    }
  }

  const prompt = useMemo(() => {
    const parts: string[] = []
    const trimmed = subject.trim()
    if (trimmed.length > 0) parts.push(trimmed)
    const addIfSet = (value: string | undefined): void => {
      if (value !== undefined && value.length > 0) parts.push(value)
    }
    if (groupVisible('group-style')) {
      addIfSet(selections['style'])
      addIfSet(selections['look'])
      addIfSet(selections['color'])
      addIfSet(selections['texture'])
    }
    if (groupVisible('group-env')) {
      addIfSet(selections['env'])
      addIfSet(selections['weather'])
    }
    if (groupVisible('group-camera')) {
      addIfSet(selections['body'])
      addIfSet(selections['focal'])
      addIfSet(selections['format'])
      addIfSet(selections['lens'])
      addIfSet(selections['aperture'])
    }
    if (groupVisible('group-angles')) {
      addIfSet(selections['shot'])
      addIfSet(selections['angle'])
    }
    if (groupVisible('group-lighting')) {
      addIfSet(selections['light'])
      addIfSet(selections['mood'])
    }
    if (groupVisible('video-group')) {
      addIfSet(videoRelation)
      addIfSet(videoMovement)
      addIfSet(videoPacing)
    }
    return parts.join(', ')
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [subject, selections, videoRelation, videoMovement, videoPacing, activeGroups])

  return (
    <Dialog
      open={open}
      onClose={onClose}
      label="Prompt Director Pro"
      maxWidth={900}
      maxHeight={820}
      testId="prompt-director"
    >
      <div className="gd-head">
        <span className="gd-tile" aria-hidden="true">
          🎬
        </span>
        <div className="gd-head-text">
          <DialogTitle>Prompt Director Pro</DialogTitle>
          <p className="gd-sub">Pick a model, then shape the shot section by section</p>
        </div>
        <IconButton label="Close" data-testid="director-close" onClick={onClose}>
          <CloseIcon size={18} />
        </IconButton>
      </div>

      <DialogBody>
        <div className="gd-director gd-director-body">
          <div className="gd-field-label">
            <label htmlFor={SUBJECT_ID}>Core Subject:</label>
            <TextArea
              id={SUBJECT_ID}
              minRows={2}
              data-testid="director-subject"
              placeholder="Describe your scene... (e.g. A futuristic samurai in neon rain)"
              value={subject}
              onChange={(event) => setSubject(event.target.value)}
              className="w-full"
            />
          </div>

          <label className="gd-field-label">
            Target model
            <Select
              data-testid="director-model"
              value={selectedModel ?? ''}
              onValueChange={(value) => {
                setSelectedModel(value.length === 0 ? null : value)
                setVideoMovement(undefined)
                setVideoPacing(undefined)
                setVideoRelation(undefined)
              }}
              placeholder="-- Choose Model to Start --"
              searchPlaceholder="Search models…"
              options={[
                ...data.imageModelKeys.map((key) => ({ value: key, label: data.models[key]?.label ?? key, group: 'Image' })),
                ...data.videoModelKeys.map((key) => ({ value: key, label: data.models[key]?.label ?? key, group: 'Video' }))
              ]}
            />
          </label>

          <hr className="gd-divider" />

          {groupVisible('group-style') ? (
            <SectionGrid icon="🎨" title="Style & Look" columns={2}>
              <Field label="Art Style" options={data.styles} value={selections['style']} onChange={(v) => set('style', v)} />
              <Field label="Film Look / LUT" options={data.looks} value={selections['look']} onChange={(v) => set('look', v)} />
              <Field label="Color Palette" options={data.colorPalettes} value={selections['color']} onChange={(v) => set('color', v)} />
              <Field label="Texture / Detail" options={data.textures} value={selections['texture']} onChange={(v) => set('texture', v)} />
            </SectionGrid>
          ) : null}

          {groupVisible('group-env') ? (
            <SectionGrid icon="🌍" title="World & Environment" columns={2}>
              <Field label="Location" options={data.environments} value={selections['env']} onChange={(v) => set('env', v)} />
              <Field label="Weather / Atmosphere" options={data.moods} value={selections['weather']} onChange={(v) => set('weather', v)} />
            </SectionGrid>
          ) : null}

          {groupVisible('group-camera') ? (
            <SectionGrid icon="📷" title="Camera Gear" columns={3}>
              <Field label="Camera Body" options={data.cameras} value={selections['body']} onChange={(v) => set('body', v)} />
              <Field label="Focal Length" options={data.focalLengths} value={selections['focal']} onChange={(v) => set('focal', v)} />
              <Field label="Film Format" options={data.filmFormats} value={selections['format']} onChange={(v) => set('format', v)} />
              <Field label="Lens" options={data.lenses} value={selections['lens']} onChange={(v) => set('lens', v)} />
              <Field label="Aperture" options={data.apertures} value={selections['aperture']} onChange={(v) => set('aperture', v)} />
            </SectionGrid>
          ) : null}

          {groupVisible('group-angles') ? (
            <SectionGrid icon="📐" title="Composition" columns={2}>
              <Field label="Shot Size" options={data.shots} value={selections['shot']} onChange={(v) => set('shot', v)} />
              <Field label="Angle" options={data.angles} value={selections['angle']} onChange={(v) => set('angle', v)} />
            </SectionGrid>
          ) : null}

          {groupVisible('group-lighting') ? (
            <SectionGrid icon="💡" title="Lighting & Mood" columns={2}>
              <Field label="Lighting" options={data.lights} value={selections['light']} onChange={(v) => set('light', v)} />
              <Field label="Mood / Time" options={data.moods} value={selections['mood']} onChange={(v) => set('mood', v)} />
            </SectionGrid>
          ) : null}

          {groupVisible('video-group') ? (
            <section className="gd-video" data-testid="director-video" aria-label="Video Movement">
              <h3 className="gd-director-section-title">
                <span aria-hidden="true">🎥</span>
                Video Movement
              </h3>
              <div className="gd-grid" style={{ '--gd-columns': 2 } as CSSProperties}>
                <Field
                  label="Subject/Camera Relation"
                  options={data.motionRelationships}
                  value={videoRelation}
                  onChange={(v) => setVideoRelation(v.length === 0 ? undefined : v)}
                />
                <Field
                  label="Camera Movement"
                  options={currentModel?.moves ?? []}
                  value={videoMovement}
                  onChange={(v) => setVideoMovement(v.length === 0 ? undefined : v)}
                />
                <Field
                  label="Pacing"
                  options={currentModel?.pace ?? []}
                  value={videoPacing}
                  onChange={(v) => setVideoPacing(v.length === 0 ? undefined : v)}
                />
              </div>
            </section>
          ) : null}

          <div className="gd-field-label">
            <span id={PREVIEW_LABEL_ID}>Preview:</span>
            <p
              className="gd-preview"
              data-testid="director-preview"
              data-empty={prompt.length === 0 ? 'true' : 'false'}
              aria-labelledby={PREVIEW_LABEL_ID}
              aria-live="polite"
              dir="auto"
            >
              {prompt.length === 0 ? 'Your prompt will appear here…' : prompt}
            </p>
          </div>
        </div>
      </DialogBody>

      <DialogActions>
        <TextButton data-testid="director-cancel" onClick={onClose}>
          Cancel
        </TextButton>
        <TonalButton onClick={randomize} data-testid="director-randomize">
          <RefreshIcon size={18} />
          Randomize Settings
        </TonalButton>
        <MagicButton
          data-testid="director-generate"
          onClick={() => {
            onGenerate(prompt)
            onClose()
          }}
        >
          <AutoFixIcon size={18} />
          GENERATE PROMPT
        </MagicButton>
      </DialogActions>
    </Dialog>
  )
}

function SectionGrid({
  icon,
  title,
  columns,
  children
}: {
  icon: string
  title: string
  columns: 2 | 3
  children: React.ReactNode
}): React.JSX.Element {
  return (
    <section className="gd-director-section" aria-label={title}>
      <h3 className="gd-director-section-title">
        <span aria-hidden="true">{icon}</span>
        {title}
      </h3>
      <div className="gd-grid" style={{ '--gd-columns': columns } as CSSProperties}>
        {children}
      </div>
    </section>
  )
}

function Field({
  label,
  options,
  value,
  onChange
}: {
  label: string
  options: readonly string[]
  value: string | undefined
  onChange: (value: string) => void
}): React.JSX.Element {
  return (
    <label className="gd-field-label">
      {label}
      <Select
        aria-label={label}
        value={value ?? ''}
        onValueChange={onChange}
        searchPlaceholder={`Search ${label.toLowerCase()}…`}
        options={[{ value: '', label: 'Not set' }, ...options.map((option) => ({ value: option, label: option }))]}
      />
    </label>
  )
}
