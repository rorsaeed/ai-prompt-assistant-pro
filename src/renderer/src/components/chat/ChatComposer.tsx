import { useState, type ReactElement, type RefObject } from 'react'
import { providerLabel, LOCAL_ENHANCER_PROVIDER_ID, LOCAL_ENHANCER_LABEL } from '@shared/config'

import type { Attachment } from '@shared/models'
import { matchComposerKey } from '../../shortcuts'
import { useChatStore } from '../../stores/chat'
import { useLocalEnhancerOwnNames } from '../../stores/local-enhancer-models'
import { currentProvider, selectedModels, useConfigStore } from '../../stores/config'

import { examplesForPrompt, usePromptStore } from '../../stores/prompts'
import { COMPOSER_FRAME } from '../../theme/layout'
import {
  ComposerCard,
  ComposerDock,
  ComposerDots,
  ComposerDropLayer,
  ComposerEditor,
  ComposerFooter,
  ComposerModelPill,
  ComposerNotice,
  ComposerSendButton,
  ComposerTool,
  ComposerTray,
  type ComposerCardState
} from '../composer/Composer'
import { PromptDirectorDialog } from '../dialogs/PromptDirectorDialog'
import { RippleButton } from '../Ripple'
import { usePageDropLayer } from '../shell/page-drop'
import { ApiSettingsDialog } from '../sidebar/ApiSettingsDialog'
import { ModelPickerDialog, SystemPromptPickerDialog, systemPromptChipLabel } from '../sidebar/QuickSettings'
import { Dialog, DialogBody } from '../ui/Dialog'
import { showSnackbar } from '../ui/Snackbar'
import { Button } from '../ui/controls'
import { Kbd } from '../ui/feedback'
import { Menu, MenuItem, MenuPopup, MenuRadioGroup, MenuRadioItem, MenuTrigger } from '../ui/Menu'
import {
  AddIcon,
  AddPhotoIcon,
  ArticleIcon,
  AutoAwesomeIcon,
  AutoFixIcon,
  KeyIcon,
  PlayArrowIcon,
  PsychologyIcon,
  RefreshIcon,
  VideoLibraryIcon,
  WarningAmberIcon
} from '../icons'
import { AttachmentPreview } from './AttachmentPreview'
import { generatingText, providerMissingKey, type ComposerSendError } from './composer-state'
import { examplePreviewText } from './send'

/**
 * The Chat composer, built from the shared parts in
 * components/composer. It owns everything the composer does that does not belong to the
 * conversation: the attach menu, the examples row and its dialog, Prompt Director, the
 * Co-Creator toggle, the model and system-prompt routes to their existing pickers, the
 * send-key switch and the drop target. Sending, retrying and stopping stay with ChatScreen,
 * which passes them in, so the send path is exactly what it was.
 *
 * Every design renders this one tree, Signal's: the busy status opens the
 * card, the send key is switched from the footer's menu, Attach is the round +, and the
 * footer holds the system prompt and the send-key menu. Only the colours, type, radii and
 * shadows the tokens carry differ between the designs.
 */

export interface ChatComposerProps {
  /** The editor, which the screen focuses after an example or a Co-Creator refinement. */
  editorRef: RefObject<HTMLTextAreaElement | null>
  onSend: (options?: { analyzeOnly?: boolean }) => void
  sendError: ComposerSendError | null
  /** Re-runs the failed answer with the existing regenerate; `null` when there is none. */
  onRetry: (() => void) | null
  onDismissError: () => void
  onOpenImage: (attachment: Attachment) => void
  onOpenVideo: (attachment: Attachment) => void
}

/** The attach menu, shared by the toolbar's + and the tray's dashed tile. */
function AttachMenu({
  trigger,
  supportsVideo,
  onPickImages,
  onPickVideos
}: {
  trigger: ReactElement
  supportsVideo: boolean
  onPickImages: () => void
  onPickVideos: () => void
}): React.JSX.Element {
  return (
    <Menu>
      <MenuTrigger render={trigger} />
      <MenuPopup label="Attach" side="top" align="start" className="min-w-[200px]">
        <MenuItem icon={<AddPhotoIcon size={16} />} onClick={onPickImages}>
          Attach Image
        </MenuItem>
        {supportsVideo ? (
          <MenuItem icon={<VideoLibraryIcon size={16} />} onClick={onPickVideos}>
            Attach Video
          </MenuItem>
        ) : null}
      </MenuPopup>
    </Menu>
  )
}

export function ChatComposer({
  editorRef,
  onSend,
  sendError,
  onRetry,
  onDismissError,
  onOpenImage,
  onOpenVideo
}: ChatComposerProps): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const patchConfig = useConfigStore((s) => s.patch)
  const draft = useChatStore((s) => s.draft)
  const setDraft = useChatStore((s) => s.setDraft)
  const uploadedFiles = useChatStore((s) => s.uploadedFiles)
  const uploadedVideos = useChatStore((s) => s.uploadedVideos)
  const addUploadedFile = useChatStore((s) => s.addUploadedFile)
  const addUploadedVideo = useChatStore((s) => s.addUploadedVideo)
  const removeUploadedFile = useChatStore((s) => s.removeUploadedFile)
  const removeUploadedVideo = useChatStore((s) => s.removeUploadedVideo)
  const isGenerating = useChatStore((s) => s.isGenerating)
  const cancelGeneration = useChatStore((s) => s.cancelGeneration)
  const coCreatorEnabled = useChatStore((s) => s.coCreatorEnabled)
  const setCoCreatorEnabled = useChatStore((s) => s.setCoCreatorEnabled)
  const promptState = usePromptStore()
  const dragging = usePageDropLayer()

  const [directorOpen, setDirectorOpen] = useState(false)
  const [examplesOpen, setExamplesOpen] = useState(false)
  const [modelPickerOpen, setModelPickerOpen] = useState(false)
  const [promptPickerOpen, setPromptPickerOpen] = useState(false)
  const [apiSettingsOpen, setApiSettingsOpen] = useState(false)

  const provider = currentProvider(config)
  const providerName = providerLabel(provider, config?.custom_providers)
  const models = selectedModels(config, provider)
  const autoSystemPrompt = config?.auto_system_prompt ?? true
  const sendWithEnter = config?.send_with_enter ?? false
  // `_pickVideos`: Google and the Local Enhancer.
  const supportsVideo = provider === 'Google' || provider === LOCAL_ENHANCER_PROVIDER_ID
  const noKey = providerMissingKey(config, provider)
  const hasAttachments = uploadedFiles.length > 0 || uploadedVideos.length > 0
  const hasText = draft.trim().length > 0
  const empty = !hasText && !hasAttachments

  const examples = examplesForPrompt(promptState, promptState.currentPromptName)
  const visibleExamples = examples.slice(0, 8)
  const showTryRow = !autoSystemPrompt && examples.length > 0
  const tryRowHidden = hasText || isGenerating

  const pickImages = async (): Promise<void> => {
    const picked = await window.api.files.pickImages()
    for (const file of picked) await addUploadedFile(file.path, file.name)
  }

  const pickVideos = async (): Promise<void> => {
    if (!supportsVideo) {
      showSnackbar(`Video upload only supported for Google and ${LOCAL_ENHANCER_LABEL}`)
      return
    }
    const picked = await window.api.files.pickVideos()
    for (const file of picked) await addUploadedVideo(file.path, file.name)
  }

  const applyExample = (text: string): void => {
    setDraft(text)
    editorRef.current?.focus()
  }

  const cardState: ComposerCardState =
    !isGenerating && sendError !== null ? 'error' : noKey ? 'nokey' : 'idle'
  const sendLabel = sendWithEnter ? 'Send (Enter)' : 'Send (Ctrl+Enter)'
  const sendChord = sendWithEnter ? 'Enter' : 'Ctrl+Enter'
  const sendKeyCaps = sendWithEnter ? '↵' : 'Ctrl+↵'
  const ownNames = useLocalEnhancerOwnNames()
  // One of the user's own files by its display name, never its opaque id.
  const busyText = ownNames(generatingText(models))
  const promptName = systemPromptChipLabel(config, promptState.currentPromptName)

  const attachMenu = (trigger: ReactElement): React.JSX.Element => (
    <AttachMenu
      trigger={trigger}
      supportsVideo={supportsVideo}
      onPickImages={() => void pickImages()}
      onPickVideos={() => void pickVideos()}
    />
  )

  const systemPromptPill = (
    <RippleButton
      className="composer-footer-pill kit-focus motion-press-chip"
      aria-haspopup="dialog"
      data-testid="composer-system-prompt"
      onClick={() => setPromptPickerOpen(true)}
    >
      <ArticleIcon size={12} />
      System prompt
      <strong dir="auto">{promptName}</strong>
    </RippleButton>
  )

  // The footer hint is a menu that writes `send_with_enter`. Each
  // choice names the key that then adds a new line.
  const sendKeyMenu = (
    <Menu>
      <MenuTrigger
        render={
          <RippleButton
            className="composer-footer-pill kit-focus motion-press-chip"
            aria-label={`Send with ${sendChord}. Change the send key`}
            data-testid="composer-send-key"
          >
            <Kbd>{sendKeyCaps}</Kbd>
            to send
          </RippleButton>
        }
      />
      <MenuPopup label="Send key" side="top" align="end" className="min-w-[220px]">
        <MenuRadioGroup
          value={sendWithEnter ? 'enter' : 'ctrl-enter'}
          onValueChange={(value: unknown) => void patchConfig({ send_with_enter: value === 'enter' })}
        >
          <MenuRadioItem value="enter" hint="Shift+Enter for a new line" testId="send-key-enter">
            Enter sends
          </MenuRadioItem>
          <MenuRadioItem value="ctrl-enter" hint="Enter for a new line" testId="send-key-ctrl-enter">
            Ctrl+Enter sends
          </MenuRadioItem>
        </MenuRadioGroup>
      </MenuPopup>
    </Menu>
  )

  const busyStatus = (
    <ComposerNotice
      tone="busy"
      glyph={<ComposerDots />}
      testId="chat-generating"
      actions={
        <span className="composer-hint">
          <Kbd>Esc</Kbd>
          to stop
        </span>
      }
    >
      {busyText}
    </ComposerNotice>
  )

  return (
    <ComposerDock kind="chat" testId="chat-composer-dock">
      {showTryRow ? (
        <div
          className="composer-try"
          data-testid="composer-try"
          data-hidden={tryRowHidden ? 'true' : undefined}
          inert={tryRowHidden}
        >
          <span className="composer-try-label">
            <AutoAwesomeIcon size={13} />
            Try
          </span>
          {visibleExamples.map((example) => (
            <RippleButton
              key={example}
              data-testid="example-chip"
              className="composer-chip kit-focus motion-press-chip"
              onClick={() => applyExample(example)}
            >
              <span className="truncate" dir="auto">
                {examplePreviewText(example, 56)}
              </span>
            </RippleButton>
          ))}
          {examples.length > visibleExamples.length ? (
            <RippleButton
              data-more="true"
              data-testid="example-more"
              className="composer-chip kit-focus motion-press-chip"
              onClick={() => setExamplesOpen(true)}
            >
              More ({examples.length})
            </RippleButton>
          ) : null}
        </div>
      ) : null}

      <ComposerCard
        state={cardState}
        dropActive={dragging}
        generating={isGenerating}
        flashKey={sendError?.id ?? null}
        testId="composer-card"
      >
        {isGenerating ? busyStatus : null}
        {!isGenerating && sendError !== null ? (
          <ComposerNotice
            tone="danger"
            glyph={<WarningAmberIcon size={16} />}
            testId="composer-error"
            onDismiss={onDismissError}
            actions={
              <>
                {onRetry !== null ? (
                  <Button variant="outlined" size="sm" data-testid="composer-retry" onClick={onRetry}>
                    <RefreshIcon size={14} />
                    Retry
                  </Button>
                ) : null}
                <Button
                  variant="text"
                  size="sm"
                  data-testid="composer-switch-model"
                  onClick={() => setModelPickerOpen(true)}
                >
                  Switch model
                </Button>
              </>
            }
          >
            {sendError.message}
          </ComposerNotice>
        ) : null}
        {!isGenerating && sendError === null && noKey ? (
          <ComposerNotice
            tone="warning"
            glyph={<KeyIcon size={16} />}
            testId="composer-no-key"
            actions={
              <Button variant="primary" size="sm" data-testid="composer-add-key" onClick={() => setApiSettingsOpen(true)}>
                <KeyIcon size={14} />
                Add API key
              </Button>
            }
          >
            <strong>{providerName} needs an API key.</strong> You can still draft here.
          </ComposerNotice>
        ) : null}

        {hasAttachments ? (
          <ComposerTray
            testId="attachment-strip"
            addTile={attachMenu(
              <RippleButton
                className="composer-tray-add kit-focus motion-press-chip"
                aria-label="Attach more"
                data-testid="composer-tray-add"
                style={{ inlineSize: COMPOSER_FRAME.thumbPx, blockSize: COMPOSER_FRAME.thumbPx }}
              >
                <AddIcon size={18} />
              </RippleButton>
            )}
            actions={
              <>
                <Button variant="tonal" size="sm" data-testid="chat-analyze" onClick={() => onSend({ analyzeOnly: true })}>
                  <AutoFixIcon size={14} />
                  {uploadedVideos.length > 0 ? 'Analyze All' : 'Analyze'}
                </Button>
              </>
            }
          >
            {uploadedFiles.map((file, index) => (
              <AttachmentPreview
                key={file.path}
                attachment={file}
                isVideo={false}
                variant="tile"
                size={COMPOSER_FRAME.thumbPx}
                tag={`IMG ${index + 1}`}
                removeDisabled={isGenerating}
                onRemove={() => void removeUploadedFile(index)}
                onOpen={() => onOpenImage(file)}
              />
            ))}
            {uploadedVideos.map((file, index) => (
              <AttachmentPreview
                key={file.path}
                attachment={file}
                isVideo
                variant="tile"
                size={COMPOSER_FRAME.thumbPx}
                tag={
                  <>
                    <PlayArrowIcon size={9} />
                    VID {uploadedFiles.length + index + 1}
                  </>
                }
                removeDisabled={isGenerating}
                onRemove={() => void removeUploadedVideo(index)}
                onOpen={() => onOpenVideo(file)}
              />
            ))}
          </ComposerTray>
        ) : null}

        <ComposerEditor
          editorRef={editorRef}
          testId="chat-composer"
          label="Message"
          placeholder="Type a message..."
          value={draft}
          readOnly={isGenerating}
          onChange={setDraft}
          onKeyDown={(event) => {
            const action = matchComposerKey(event, { sendWithEnter })
            if (action === 'send') {
              event.preventDefault()
              onSend()
            }
            // 'newline' is produced by leaving the event unhandled.
          }}
        />

        <div className="composer-bar">
          <div className="composer-bar-start">
            {attachMenu(
              <ComposerTool
                label="Attach"
                iconOnly
                glyph={<AddIcon size={18} className="composer-plus" />}
                data-testid="chat-attach"
              />
            )}
            <ComposerTool
              label="Prompt Director"
              visibleLabel="Director"
              glyph={<AutoFixIcon size={16} magic />}
              magic
              accentGlyph
              data-testid="chat-prompt-director"
              onClick={() => setDirectorOpen(true)}
            />
            <ComposerTool
              label="Proactive Co-Creator"
              visibleLabel="Co-Creator"
              glyph={<PsychologyIcon size={16} />}
              aria-pressed={coCreatorEnabled}
              tag={coCreatorEnabled ? 'ON' : undefined}
              data-testid="chat-co-creator-toggle"
              onClick={() => setCoCreatorEnabled(!coCreatorEnabled)}
            />
          </div>
          <div className="composer-bar-end">
            <ComposerModelPill
              provider={providerName}
              models={models}
              warn={noKey || models.length === 0}
              testId="composer-model"
              onClick={() => setModelPickerOpen(true)}
            />
            {isGenerating ? (
              <ComposerSendButton
                role="stop"
                label="Stop"
                tooltip="Stop generating"
                tooltipKbd="Esc"
                testId="chat-stop"
                onClick={cancelGeneration}
              />
            ) : (
              <ComposerSendButton
                role="send"
                label={sendLabel}
                tooltip={empty ? 'Write a prompt first' : noKey ? 'Add an API key first' : 'Send'}
                tooltipKbd={empty || noKey ? undefined : sendChord}
                muted={empty || noKey}
                inert={empty}
                testId="chat-send"
                onClick={() => onSend()}
              />
            )}
          </div>
        </div>

        {dragging ? (
          <ComposerDropLayer
            testId="composer-drop-layer"
            title="Drop to attach"
            detail={supportsVideo ? 'Images or videos' : `Images · videos need Google or ${LOCAL_ENHANCER_LABEL}`}
          />
        ) : null}
      </ComposerCard>

      <ComposerFooter>
        {systemPromptPill}
        <span className="composer-footer-end">{sendKeyMenu}</span>
      </ComposerFooter>

      <PromptDirectorDialog
        open={directorOpen}
        onClose={() => setDirectorOpen(false)}
        onGenerate={(result) => {
          if (result.length === 0) return
          const existing = useChatStore.getState().draft.trim()
          setDraft(existing.length === 0 ? result : `${existing}, ${result}`)
          editorRef.current?.focus()
        }}
      />

      <Dialog
        open={examplesOpen}
        onClose={() => setExamplesOpen(false)}
        label="Example Prompts"
        testId="examples-dialog"
        maxWidth={640}
        maxHeight={560}
      >
        <div className="px-md pt-md">
          <h2 className="font-display text-fs-xl font-semibold text-fg">Example Prompts</h2>
          <p className="pt-sm text-fs-sm text-fg-muted">Tap any example to paste it into the message box.</p>
        </div>
        <DialogBody>
          <div className="flex flex-wrap gap-sm">
            {examples.map((example) => (
              <RippleButton
                key={example}
                className="kit-focus max-w-[360px] rounded-ui-lg border border-line bg-surface-sunken px-3 py-[10px] text-start text-fs-xs font-medium text-fg motion-press-chip"
                onClick={() => {
                  setExamplesOpen(false)
                  applyExample(example)
                }}
              >
                <span dir="auto">{example}</span>
              </RippleButton>
            ))}
          </div>
        </DialogBody>
      </Dialog>

      <ModelPickerDialog open={modelPickerOpen} onClose={() => setModelPickerOpen(false)} />
      <SystemPromptPickerDialog open={promptPickerOpen} onClose={() => setPromptPickerOpen(false)} />
      <ApiSettingsDialog open={apiSettingsOpen} onClose={() => setApiSettingsOpen(false)} />
    </ComposerDock>
  )
}
