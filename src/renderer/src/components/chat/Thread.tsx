import { useId, useMemo, useState } from 'react'
import type { Attachment, UiMessage } from '@shared/models'
import {
  AutoAwesomeIcon,
  CopyIcon,
  DeleteIcon,
  ExpandMoreIcon,
  InfoIcon,
  PsychologyIcon,
  RefreshIcon,
  SpeedIcon,
  TagIcon,
  TimerIcon
} from '../icons'
import { useLocalEnhancerOwnNames } from '../../stores/local-enhancer-models'
import { IconButton } from '../ui/controls'
import { showSnackbar } from '../ui/Snackbar'
import { AttachmentPreview } from './AttachmentPreview'
import { InteractiveCoCreatorBubble } from './InteractiveCoCreatorBubble'
import { MarkdownWithCodeBlocks } from './Markdown'

/**
 * The Chat thread: the messages of one conversation in the active design.
 *
 * One tree, drawn Signal's way in every design (`chat/thread.css`): the user's
 * message a raised bubble with its tail at the end, the assistant's flat under a small accent
 * mark and the model name in the monospace face, its actions — three icon buttons named by
 * their labels and tooltips — shown on hover. The thinking block, the full-JSON block and the
 * generation statistics sit inside the answer.
 *
 * Several answers in a row to one message (several models selected, or a regenerate) form a
 * group, every answer shown at once as a card: side by side when the column is wide enough,
 * stacked below that.
 */

/** The compatibility warning the send path adds as an assistant message (ChatScreen). */
const WARNING_MODEL = '⚠ Warning'

export type ThreadBlock =
  | { readonly kind: 'message'; readonly index: number }
  | { readonly kind: 'answers'; readonly indices: readonly number[] }

function isAnswer(message: UiMessage): boolean {
  return (
    message.role === 'assistant' &&
    message.model !== WARNING_MODEL &&
    message.beliefGraphData == null
  )
}

/**
 * The thread's blocks: each message on its own, except a run of two or more consecutive
 * answers, which is one group. Purely presentational: the messages and their order are the
 * store's.
 */
export function threadBlocks(messages: readonly UiMessage[]): ThreadBlock[] {
  const blocks: ThreadBlock[] = []
  let run: number[] = []
  const flush = (): void => {
    if (run.length >= 2) blocks.push({ kind: 'answers', indices: run })
    else for (const index of run) blocks.push({ kind: 'message', index })
    run = []
  }
  messages.forEach((message, index) => {
    if (isAnswer(message)) {
      run.push(index)
      return
    }
    flush()
    blocks.push({ kind: 'message', index })
  })
  flush()
  return blocks
}

export interface ThreadActions {
  onDelete: (index: number) => void
  onRegenerate: (index: number) => void
  onShowImage: (attachment: Attachment) => void
  onShowVideo: (attachment: Attachment) => void
  onRefinedAndSent: (prompt: string) => void
  onRefinedAndPopulated: (prompt: string) => void
}

export function ChatThread({
  messages,
  isGenerating,
  actions
}: {
  messages: readonly UiMessage[]
  isGenerating: boolean
  actions: ThreadActions
}): React.JSX.Element {
  const blocks = useMemo(() => threadBlocks(messages), [messages])
  const lastIndex = messages.length - 1

  const item = (index: number): React.JSX.Element | null => {
    const message = messages[index]
    if (message === undefined) return null
    return (
      <MessageItem
        key={message.id}
        message={message}
        index={index}
        messages={messages}
        isLast={index === lastIndex}
        isGenerating={isGenerating}
        actions={actions}
      />
    )
  }

  // Every run of answers, a lone one included, is drawn through AnswerGroup at a key taken from
  // the message before it, so an answer keeps its element (and an open fold) when a second one
  // joins it or a member is deleted.
  const group = (indices: readonly number[]): React.JSX.Element => (
    <AnswerGroup
      key={`answers-after-${messages[indices[0]! - 1]?.id ?? 'start'}`}
      indices={indices}
      messages={messages}
      render={item}
    />
  )

  return (
    <div className="chat-thread">
      {blocks.map((block) => {
        if (block.kind === 'answers') return group(block.indices)
        const message = messages[block.index]
        return message !== undefined && isAnswer(message) ? group([block.index]) : item(block.index)
      })}
    </div>
  )
}

/** Several answers to one message, every one shown: side-by-side cards, stacked when narrow. */
function AnswerGroup({
  indices,
  messages,
  render
}: {
  indices: readonly number[]
  messages: readonly UiMessage[]
  render: (index: number) => React.JSX.Element | null
}): React.JSX.Element {
  const ids = indices.map((i) => messages[i]?.id ?? String(i))
  const models = new Set(indices.map((i) => messages[i]?.model ?? ''))
  const count = indices.length
  const single = count < 2
  const summary = models.size === count ? `${count} models answered` : `${count} answers`

  return (
    <section
      className="chat-answers"
      data-single={single ? 'true' : undefined}
      aria-label={single ? undefined : summary}
      data-testid={single ? undefined : 'chat-answers'}
    >
      {!single && (
        <div className="chat-answers-head">
          <span className="chat-answers-label">{summary}</span>
          <span className="chat-answers-rule" aria-hidden="true" />
        </div>
      )}
      <div className="chat-answers-list">
        {indices.map((i, n) => (
          <div key={ids[n]} className="chat-answer">
            {render(i)}
          </div>
        ))}
      </div>
    </section>
  )
}

// ─── one message ─────────────────────────────────────────────────────────

function MessageItem({
  message,
  index,
  messages,
  isLast,
  isGenerating,
  actions
}: {
  message: UiMessage
  index: number
  messages: readonly UiMessage[]
  isLast: boolean
  isGenerating: boolean
  actions: ThreadActions
}): React.JSX.Element {
  const isUser = message.role === 'user'
  const [thinkingOpen, setThinkingOpen] = useState(false)
  const ownNames = useLocalEnhancerOwnNames()

  const originalPrompt = useMemo(() => {
    for (let i = index - 1; i >= 0; i -= 1) {
      const candidate = messages[i]
      if (candidate?.role === 'user') return candidate.content
    }
    return ''
  }, [index, messages])

  const media =
    (message.images?.length ?? 0) > 0 || (message.videos?.length ?? 0) > 0 ? (
      <div className="chat-msg-media">
        {message.images?.map((image) => (
          <AttachmentPreview
            key={image.path}
            attachment={image}
            isVideo={false}
            variant="message"
            onOpen={() => actions.onShowImage(image)}
          />
        ))}
        {message.videos?.map((video) => (
          <AttachmentPreview
            key={video.path}
            attachment={video}
            isVideo
            variant="message"
            onOpen={() => actions.onShowVideo(video)}
          />
        ))}
      </div>
    ) : null

  const rowActions = (
    <MessageActions
      isUser={isUser}
      isLast={isLast}
      isGenerating={isGenerating}
      text={message.displayContent}
      onDelete={() => actions.onDelete(index)}
      onRegenerate={() => actions.onRegenerate(index)}
    />
  )

  if (isUser) {
    return (
      <div className="chat-msg" data-role="user" data-testid={`message-${message.role}`}>
        <span className="sr-only">You</span>
        {media}
        {message.displayContent.length > 0 ? (
          <div className="chat-bubble" dir="auto">
            <MarkdownWithCodeBlocks data={message.displayContent} preserveLineBreaks />
          </div>
        ) : null}
        {rowActions}
      </div>
    )
  }

  // An answer from one of the user's own files is headed by its display name, never its opaque id (the
  // message keeps the id it was stored with).
  const stored = message.model ?? 'Assistant'
  const model = ownNames(stored)
  const isCoCreator = message.beliefGraphData != null && message.clarificationsData != null
  const hasThinking = message.thinking != null && message.thinking.length > 0

  return (
    <div className="chat-msg" data-role="assistant" data-testid={`message-${message.role}`}>
      <div className="chat-msg-head">
        <span className="chat-ai-mark" aria-hidden="true">
          {isCoCreator ? <PsychologyIcon size={13} /> : <AutoAwesomeIcon size={13} />}
        </span>
        <span className="chat-msg-model" dir="auto">
          {model}
        </span>
      </div>

      <div className="chat-msg-body">
        {hasThinking ? (
          <ThreadSection
            open={thinkingOpen}
            onToggle={() => setThinkingOpen((v) => !v)}
            icon={<PsychologyIcon size={14} />}
            title="Thinking"
            testId="thinking-section"
          >
            <MarkdownWithCodeBlocks data={message.thinking ?? ''} compact />
          </ThreadSection>
        ) : null}

        {isCoCreator ? (
          <InteractiveCoCreatorBubble
            draftKey={message.id}
            beliefGraphData={message.beliefGraphData ?? {}}
            clarificationsData={message.clarificationsData ?? []}
            originalPrompt={originalPrompt}
            model={(message.model ?? '').replace(' (Co-Creator)', '')}
            onRefinedAndSent={actions.onRefinedAndSent}
            onRefinedAndPopulated={actions.onRefinedAndPopulated}
          />
        ) : message.displayContent.length === 0 && hasThinking ? (
          <p className="chat-thinking-placeholder">Thinking...</p>
        ) : (
          <div className="chat-answer-text">
            <MarkdownWithCodeBlocks data={message.displayContent} />
          </div>
        )}

        {message.generationStats != null ? <GenerationStats stats={message.generationStats} /> : null}
        {media}
        {rowActions}
      </div>
    </div>
  )
}

/**
 * Copy, regenerate (answers only) and delete. Shown on hover, on keyboard focus inside the
 * message, under the last message and always without a hover-capable pointer. Three icon
 * buttons, each named by its aria-label and shown by its tooltip.
 */
function MessageActions({
  isUser,
  isLast,
  isGenerating,
  text,
  onDelete,
  onRegenerate
}: {
  isUser: boolean
  isLast: boolean
  isGenerating: boolean
  text: string
  onDelete: () => void
  onRegenerate: () => void
}): React.JSX.Element {
  return (
    <div className="chat-msg-actions" role="group" aria-label="Message actions" data-last={isLast ? 'true' : undefined}>
      <IconButton
        label="Copy"
        size="sm"
        data-testid="message-copy"
        onClick={() => {
          void navigator.clipboard.writeText(text)
          showSnackbar(isUser ? 'Message copied to clipboard' : 'Response copied to clipboard', 1000)
        }}
      >
        <CopyIcon size={16} />
      </IconButton>
      {!isUser ? (
        <IconButton
          label="Regenerate"
          size="sm"
          data-testid="message-regenerate"
          disabled={isGenerating}
          onClick={onRegenerate}
        >
          <RefreshIcon size={16} />
        </IconButton>
      ) : null}
      <IconButton
        label="Delete"
        size="sm"
        data-testid="message-delete"
        disabled={isGenerating}
        onClick={onDelete}
      >
        <DeleteIcon size={16} />
      </IconButton>
    </div>
  )
}

/** A foldable block inside an answer: the model's reasoning, or the full JSON. Collapsed at first. */
export function ThreadSection({
  open,
  onToggle,
  icon,
  title,
  children,
  testId
}: {
  open: boolean
  onToggle: () => void
  icon: React.ReactNode
  title: string
  children: React.ReactNode
  testId: string
}): React.JSX.Element {
  const bodyId = useId()
  return (
    <div className="chat-fold" data-open={open ? 'true' : 'false'} data-testid={testId}>
      <button
        type="button"
        className="chat-fold-head kit-focus"
        aria-expanded={open}
        aria-controls={open ? bodyId : undefined}
        onClick={onToggle}
      >
        <span className="chat-fold-icon" aria-hidden="true">
          {icon}
        </span>
        <span className="chat-fold-title">{title}</span>
        <span className="chat-fold-chevron motion-disclosure" aria-hidden="true">
          <ExpandMoreIcon size={14} />
        </span>
      </button>
      {open ? (
        <div className="chat-fold-body motion-item-in" id={bodyId}>
          {children}
        </div>
      ) : null}
    </div>
  )
}

/** `_buildGenerationStatsBar`. */
function GenerationStats({
  stats
}: {
  stats: NonNullable<UiMessage['generationStats']>
}): React.JSX.Element | null {
  const parts: { label: string; icon: React.JSX.Element }[] = []
  if (stats.tokensPerSecond != null) {
    parts.push({ label: `${stats.tokensPerSecond.toFixed(2)} tok/sec`, icon: <SpeedIcon size={12} /> })
  }
  if (stats.completionTokens != null) {
    parts.push({ label: `${stats.completionTokens} tokens`, icon: <TagIcon size={12} /> })
  }
  if (stats.durationSeconds != null) {
    parts.push({ label: `${stats.durationSeconds.toFixed(2)}s`, icon: <TimerIcon size={12} /> })
  }
  if (stats.stopReason != null) {
    parts.push({ label: `Stop reason: ${stats.stopReason}`, icon: <InfoIcon size={12} /> })
  }
  if (parts.length === 0) return null

  return (
    <div className="chat-stats" data-testid="generation-stats">
      {parts.map((part) => (
        <span key={part.label} className="chat-stat">
          {part.icon}
          <span dir="ltr">{part.label}</span>
        </span>
      ))}
    </div>
  )
}
