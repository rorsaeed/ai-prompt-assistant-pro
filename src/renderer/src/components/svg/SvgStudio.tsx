import { useCallback, useEffect, useRef, type ReactNode } from 'react'
import { selectedModels as selectedModelsOf, useConfigStore } from '../../stores/config'

import { providerLabel, LOCAL_ENHANCER_PROVIDER_ID, LOCAL_ENHANCER_LABEL } from '@shared/config'

import { useLocalEnhancerOwnNames } from '../../stores/local-enhancer-models'
import { useSvgStore } from '../../stores/svg'
import { COMPOSER_FRAME } from '../../theme/layout'
import { prefersReducedMotion } from '../../theme/motion'
import { EmptyState, Kbd } from '../ui/feedback'
import { SegmentedControl, SuggestionChip } from '../ui/controls'
import { showSnackbar } from '../ui/Snackbar'
import {
  ComposerCard,
  ComposerDock,
  ComposerDots,
  ComposerDropLayer,
  ComposerEditor,
  ComposerFooter,
  ComposerNotice,
  ComposerSendButton,
  ComposerTool
} from '../composer/Composer'
import { usePageDropLayer } from '../shell/page-drop'

import { AddPhotoIcon, AutoAwesomeIcon, DrawIcon, ImageIcon, SendIcon } from '../icons'
import { SvgResultCard } from './SvgResultCard'
import { resolveStudioProvider } from '../../stores/studio-provider'
import { StudioImageThumb, StudioHeader, StudioLoading } from '../studio/StudioParts'
import { StudioSettingsLink, StudioProviderNotice } from '../studio/StudioSettingsLink'

/**
 * Port of `SvgGenerationScreen`, on the
 * composer frame and the studio parts.
 *
 * A feed of results over a fixed composer. There is no session storage, no history panel
 * entry and no search — `_results` lives only in the screen and is lost on restart,
 * so nothing here touches SQLite.
 *
 * The arrangement is Signal's in every design: the mode and the reference at
 * the top and the model beside Generate. Nothing here depends on the design, so switching it
 * never remounts the editor, and the draft and a run in flight survive.
 */

/** `:311-318`, in order. The casing inconsistency in the last two is the source's. */
const SUGGESTIONS: readonly string[] = [
  'Retro Camera',
  'Space Rocket',
  'Origami Bird',
  'Isometric House',
  'Cyberpunk Helmet',
  'Japanese Pagoda',
  'A glowing magical potion bottle',
  'A spinning futuristic space station'
]

/** The two segments of `_buildToggle` (`:494-519`), in order. */
const MODES = [
  { value: 'static', label: 'Static' },
  { value: 'animated', label: 'Animated' }
] as const

/**
 * `_scrollController.animateTo(maxScrollExtent + 400, 300ms, Curves.easeOut)`
 * (`:194-198`).
 *
 * `scrollTo({behavior:'smooth'})` would be a UA-defined curve and duration, so
 * the 300 ms easeOut is driven explicitly. The `+ 400` over-scroll is kept and
 * the browser clamps it, exactly as Flutter's position does (WIDGET-SPEC D12).
 * `frames` holds the pending frame so an unmount can cancel it.
 */
function animateScrollToBottom(element: HTMLElement, frames: { current: number | null }): void {
  const target = element.scrollHeight - element.clientHeight + 400
  const start = element.scrollTop
  const distance = target - start
  if (distance <= 0) return
  // motion.md §4.6: with less motion requested, arrive at once instead of easing there.
  if (prefersReducedMotion()) {
    element.scrollTop = target
    return
  }
  const startedAt = performance.now()
  const step = (now: number): void => {
    const t = Math.min(1, (now - startedAt) / 300)
    // Curves.easeOut → cubic-bezier(0, 0, 0.58, 1); 1-(1-t)^3 is within a pixel
    // of it over 300 ms and needs no solver.
    element.scrollTop = start + distance * (1 - Math.pow(1 - t, 3))
    frames.current = t < 1 ? requestAnimationFrame(step) : null
  }
  frames.current = requestAnimationFrame(step)
}

export function SvgStudio(): React.JSX.Element {
  const svg = useSvgStore()
  const config = useConfigStore((s) => s.config)
  const dragging = usePageDropLayer()
  const scrollRef = useRef<HTMLDivElement | null>(null)
  const textareaRef = useRef<HTMLTextAreaElement | null>(null)
  const frames = useRef<number | null>(null)

  useEffect(
    () => () => {
      if (frames.current !== null) cancelAnimationFrame(frames.current)
    },
    []
  )

  // `context.watch<ConfigProvider>` at `:525` has no selector, so any config
  // change rebuilds this whole subtree. The same coarse subscription is kept
  // rather than narrowing it.
  // The chat provider, or SVG Studio's own from Settings while it is available.
  const choice = resolveStudioProvider(config, config?.svg_studio_provider_override, 'SVG Studio')
  const provider = choice.provider
  // One of the user's own files by its name; what is sent stays its id (`handleGenerate`).
  const ownNames = useLocalEnhancerOwnNames()
  const modelName = choice.model === null ? 'None' : ownNames(choice.model)

  const scrollToBottom = useCallback(() => {
    if (frames.current !== null) cancelAnimationFrame(frames.current)
    frames.current = requestAnimationFrame(() => {
      frames.current = null
      const el = scrollRef.current
      if (el !== null) animateScrollToBottom(el, frames)
    })
  }, [])

  /** `_generateSvg`'s guard ladder (`:117-156`). Order and copy are load-bearing. */
  const handleGenerate = async (): Promise<void> => {
    const prompt = svg.prompt.trim()
    // Silent no-op: no snackbar, no shake, no focus (`:119`).
    if (prompt.length === 0 && svg.referenceImagePath === null) return

    // Reachable: it is a chat-only
    // provider with no image endpoint, so SVG generation refuses it first, as
    // the Dart does (`:117-123`).
    if (provider === LOCAL_ENHANCER_PROVIDER_ID) {
      showSnackbar(`SVG generation is not supported with ${LOCAL_ENHANCER_LABEL}.`)
      return
    }

    if (provider === 'Google' && !hasGoogleKey()) {
      showSnackbar('Please set your Google API Key in Settings first.')
      return
    }

    // An override names its own model.
    const model = choice.overridden
      ? (choice.model ?? undefined)
      : selectedModelsOf(useConfigStore.getState().config, provider)[0]
    if (model === undefined) {
      showSnackbar('Please select a model in the sidebar first.')
      return
    }

    // Only a successful run scrolls (`:191-200`).
    if (await svg.generateSvg({ provider, model })) scrollToBottom()
  }

  /**
   * `config.getProviderApiKey('Google') ?? config.config.googleApiKey` (`:137`).
   * The renderer is told `has_api_key`, never the key itself.
   */
  const hasGoogleKey = (): boolean => {
    if (config === null) return false
    return (config.providers['Google']?.has_api_key ?? false) || config.has_google_api_key
  }

  /** `_pickReferenceImage` (`:232-239`) — `FileType.image`, first file only. */
  const pickReferenceImage = async (): Promise<void> => {
    const picked = await window.api.files.pickImages({ multiple: false })
    const first = picked[0]
    if (first === undefined) return
    svg.setReferenceImagePath(first.path)
  }

  const glyphPx = 14
  const modeText = svg.isAnimated ? 'Animated' : 'Static'
  const resultCount = svg.results.length
  // `handleGenerate` refuses an empty prompt with no reference, so Generate looks it.
  const emptyBlocked = svg.prompt.trim().length === 0 && svg.referenceImagePath === null

  /** `_buildToggle` (`:479-522`). Deliberately **not** disabled while generating. */
  const modeControl = (
    <SegmentedControl
      key="mode"
      label="Mode"
      size="sm"
      className="svg-mode"
      value={svg.isAnimated ? 'animated' : 'static'}
      onChange={(next) => svg.setAnimated(next === 'animated')}
      options={MODES.map((mode) => ({
        value: mode.value,
        testId: `svg-mode-${mode.value}`,
        label: (
          <>
            {mode.value === 'animated' ? <AutoAwesomeIcon size={glyphPx} /> : <ImageIcon size={glyphPx} />}
            {mode.label}
          </>
        )
      }))}
    />
  )

  /**
   * `_buildProviderModelInfo` (`:524-559`): which provider and model a run will use. It is an
   * indicator, not a picker — the choice is made in the settings panel, as before.
   */
  const modelIndicator = (
    <span key="model" className="svg-model" title="Provider / Model">
      <span className="svg-model-tile" aria-hidden="true">
        {providerLabel(provider, config?.custom_providers).charAt(0).toUpperCase()}
      </span>
      <span className="svg-model-name" data-testid="svg-provider-model">
        {providerLabel(provider, config?.custom_providers)}: <bdi>{modelName}</bdi>
      </span>
    </span>
  )

  // The reference thumbnail (`:336-390`).
  const reference =
    svg.referenceImagePath === null ? null : (
      <StudioImageThumb
        key="reference"
        path={svg.referenceImagePath}
        size={COMPOSER_FRAME.thumbPx}
        name="Reference image"
        tag="Reference"
        testId="svg-reference-tile"
        removeLabel="Remove reference image"
        removeTestId="svg-reference-remove"
        onRemove={() => svg.setReferenceImagePath(null)}
      />
    )

  const attach = (
    <ComposerTool
      key="attach"
      label="Upload reference image"
      visibleLabel="Reference"
      glyph={<AddPhotoIcon size={18} />}
      disabled={svg.isGenerating}
      data-testid="svg-attach"
      onClick={() => void pickReferenceImage()}
    />
  )

  const editor = (
    <ComposerEditor
      key="editor"
      editorRef={textareaRef}
      testId="svg-prompt-input"
      label="Describe an object, icon, or scene..."
      placeholder="Describe an object, icon, or scene..."
      value={svg.prompt}
      disabled={svg.isGenerating}
      onChange={svg.setPrompt}
      onKeyDown={(event) => {
        // `textInputAction: TextInputAction.send` + `onSubmitted` (`:443-444`). A
        // multiline `TextField` on Windows fires `onSubmitted` on Enter; a `<textarea>`
        // would insert a newline instead, so it is intercepted (risk 13).
        if (event.key === 'Enter' && !event.shiftKey) {
          event.preventDefault()
          void handleGenerate()
        }
      }}
    />
  )

  // Never disabled — it toggles (`:458-459`).
  const send = svg.isGenerating ? (
    <ComposerSendButton
      key="send"
      role="stop"
      label="Stop generation"
      text="Stop"
      tooltip="Stop generating"
      tooltipKbd="Esc"
      testId="svg-send"
      onClick={() => svg.cancelGeneration()}
    />
  ) : (
    <ComposerSendButton
      key="send"
      role="send"
      label="Generate SVG"
      text="Generate SVG"
      glyph={<SendIcon size={16} />}
      tooltip={emptyBlocked ? 'Write a prompt or add a reference first' : 'Generate'}
      {...(emptyBlocked ? {} : { tooltipKbd: 'Enter' })}
      muted={emptyBlocked}
      inert={emptyBlocked}
      testId="svg-send"
      onClick={() => void handleGenerate()}
    />
  )

  // The busy line, the mode and the reference at the top, the editor, then Reference at the
  // start of the bar and the model beside Generate at its end.
  const children: ReactNode[] = [
    svg.isGenerating ? (
      <ComposerNotice
        key="busy"
        tone="busy"
        glyph={<ComposerDots />}
        testId="svg-generating"
        actions={
          <span className="composer-hint">
            <Kbd>Esc</Kbd>
            to stop
          </span>
        }
      >
        Generating vector art with <bdi>{modelName}</bdi>…
      </ComposerNotice>
    ) : null,
    <div key="top" className="studio-top">
      {modeControl}
      {reference}
    </div>,
    editor,
    <div key="bar" className="composer-bar">
      <div className="composer-bar-start">{attach}</div>
      <div className="composer-bar-end">
        {modelIndicator}
        {send}
      </div>
    </div>
  ]

  return (
    <div className="relative flex h-full flex-col" data-testid="svg-studio">
      <StudioHeader
        testId="svg-header"
        title="SVG Studio"
        subtitle={`${modelName} · ${modeText} · ${resultCount} ${resultCount === 1 ? 'result' : 'results'}`}
      >
        <StudioSettingsLink testId="svg-studio-settings" />
      </StudioHeader>
      <StudioProviderNotice notice={choice.notice} testId="svg-provider-notice" />

      <div ref={scrollRef} className="studio-scroll composer-clearance svg-scroll">
        {svg.results.length === 0 ? (
          /* DEFECT (WIDGET-SPEC D1): `:251` branches on `_results.isEmpty`
             alone, so the very first generation renders the empty state and the
             loading card is never built — a user sees no progress indicator in
             the feed until the second run. Reproduced; the composer's busy line
             covers the first run. */
          <div className="motion-page-in h-full">
            <EmptyState
              icon={<DrawIcon size={48} />}
              title="Create vector art with AI"
              subtitle="Describe an object, icon, or scene and we'll render it as SVG"
              hint="For best results, use a powerful model such as Gemini 3 Pro."
            />
          </div>
        ) : (
          <div className="svg-feed">
            {svg.results.map((result) => (
              <SvgResultCard key={result.id} result={result} />
            ))}
            {svg.isGenerating ? (
              <StudioLoading
                testId="svg-loading-card"
                ratio={2}
                title="Generating vector art..."
                detail="This may take a moment"
              />
            ) : null}
          </div>
        )}
      </div>

      <ComposerDock kind="studio" testId="svg-composer-dock">
        {/* Quick suggestions (`:304-333`), over the frame. */}
        <div className="svg-suggest" role="group" aria-label="Suggestions">
          <span className="svg-suggest-label" aria-hidden="true">
            <AutoAwesomeIcon size={12} />
            Try
          </span>
          <div className="svg-suggest-scroll">
            {SUGGESTIONS.map((suggestion) => (
              <SuggestionChip
                key={suggestion}
                testId={`svg-suggestion-${suggestion}`}
                label={suggestion}
                disabled={svg.isGenerating}
                onClick={() => svg.setPrompt(suggestion)}
              />
            ))}
          </div>
        </div>
        <ComposerCard
          state="idle"
          dropActive={dragging}
          generating={svg.isGenerating}
          flashKey={null}
          testId="svg-composer"
        >
          {children}
          {dragging ? (
            <ComposerDropLayer
              testId="svg-drop-layer"
              title="Drop a reference image for SVG generation"
              detail="The first image becomes the reference"
            />
          ) : null}
        </ComposerCard>
        <ComposerFooter>
          <span className="composer-footer-end composer-hint">
            <Kbd>↵</Kbd>
            to generate
            <Kbd>Shift+↵</Kbd>
            new line
          </span>
        </ComposerFooter>
      </ComposerDock>
    </div>
  )
}
