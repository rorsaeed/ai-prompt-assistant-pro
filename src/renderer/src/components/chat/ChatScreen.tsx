import { useCallback, useEffect, useRef, useState } from 'react'

import type { Attachment, UiMessage } from '@shared/models'
import { useChatStore } from '../../stores/chat'
import { localEnhancerCatalogNamesIn, localEnhancerOwnModelsOf, localEnhancerOwnNamesIn, useLocalEnhancerModelsStore } from '../../stores/local-enhancer-models'
import { useLocalEnhancerStore } from '../../stores/local-enhancer'
import { currentProvider, selectedModels, useConfigStore } from '../../stores/config'
import { useHistoryStore } from '../../stores/history'
import {
  promptsByCategory,
  typesForPrompt,
  usePromptStore
} from '../../stores/prompts'
import { showSnackbar } from '../ui/Snackbar'
import { EmptyState } from '../ui/feedback'
import { ChatBubbleOutlineIcon } from '../icons'
import { ChatComposer } from './ChatComposer'
import { ChatHeader } from './ChatHeader'
import type { ComposerSendError } from './composer-state'
import { ImagePreviewDialog, VideoPreviewDialog } from './MediaPreview'
import {
  buildCompatibilityWarning,
  messagesForRequest,
  resolveSystemPrompt,
  runStreamingRequest
} from './send'
import { ChatThread, type ThreadActions } from './Thread'

import { useLocalEnhancerPreflight } from './useLocalEnhancerPreflight'

import { LOCAL_ENHANCER_PROVIDER_ID } from '@shared/config'

interface SendOptions {
  analyzeOnly?: boolean
}

/**
 * Message list, composer, streaming assembly with `<think>` filtering,
 * cancellation, attachments, the co-creator and every message action.
 */

function newId(): string {
  return crypto.randomUUID()
}

export function ChatScreen(): React.JSX.Element {
  const chat = useChatStore()
  const config = useConfigStore((s) => s.config)
  const promptState = usePromptStore()
  const history = useHistoryStore()

  const scrollRef = useRef<HTMLDivElement | null>(null)
  const composerRef = useRef<HTMLTextAreaElement | null>(null)
  const [imagePreview, setImagePreview] = useState<Attachment | null>(null)
  const [videoPreview, setVideoPreview] = useState<Attachment | null>(null)
  const localEnhancer = useLocalEnhancerPreflight()
  // The send that goes on after a pre-flight is the one of the screen as it is by then.
  const sendMessageRef = useRef<(options: SendOptions) => Promise<void>>(() => Promise.resolve())

  const provider = currentProvider(config)
  // Read when a request is made: a CLI engine's pre-flight may have chosen the model just before.
  const chosenModels = useCallback(
    (): string[] => selectedModels(useConfigStore.getState().config, provider),
    [provider]
  )
  const autoSystemPrompt = config?.auto_system_prompt ?? true

  /**
   * The composer's error state: the message the
   * snackbar reports for a failed send, and the failed answer Retry regenerates. It clears on
   * the next send, on its ✕, and when another conversation is opened or a new one started.
   */
  const [sendError, setSendError] = useState<ComposerSendError | null>(null)
  const sendErrorSeq = useRef(0)
  const reportSendError = useCallback((message: string, retryMessageId: string | null): void => {
    sendErrorSeq.current += 1
    setSendError({ id: sendErrorSeq.current, message, retryMessageId })
  }, [])
  /** A send refused before anything went out: announced as before, and shown in the composer. */
  const refuseSend = useCallback(
    (message: string): void => {
      showSnackbar(message)
      reportSendError(message, null)
    },
    [reportSendError]
  )
  useEffect(
    () =>
      useChatStore.subscribe((state, previous) => {
        // A first save gives a new conversation its id and leaves the messages alone; opening a
        // conversation replaces them. Only a switch away, or an open, clears the line.
        if (
          state.currentChatId !== previous.currentChatId &&
          (previous.currentChatId !== null || state.messages !== previous.messages)
        ) {
          setSendError(null)
        }
      }),
    []
  )

  // Restore the scroll offset a tab switch left behind (F-9: the route
  // unmounts, so the offset lives in the store).
  useEffect(() => {
    const node = scrollRef.current
    if (node !== null) node.scrollTop = chat.scrollTop
    // Restore once on mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  /**
   * Mirrors the original's `if (_scrollController.hasClients)` guard: a scroll
   * is a nicety and must never be able to abort a send.
   */
  const scrollToBottom = useCallback((smooth: boolean) => {
    const node = scrollRef.current
    if (node === null) return
    if (typeof node.scrollTo === 'function') {
      node.scrollTo({ top: node.scrollHeight, behavior: smooth ? 'smooth' : 'auto' })
    } else {
      node.scrollTop = node.scrollHeight
    }
  }, [])

  // ── Message factories ──

  const createUserMessage = useCallback((content: string): UiMessage => {
    const { uploadedFiles, uploadedVideos } = useChatStore.getState()
    return {
      id: newId(),
      role: 'user',
      content,
      displayContent: content,
      images: uploadedFiles.length > 0 ? [...uploadedFiles] : null,
      videos: uploadedVideos.length > 0 ? [...uploadedVideos] : null
    }
  }, [])

  const createAssistantMessage = (content: string, model: string): UiMessage => ({
    id: newId(),
    role: 'assistant',
    content,
    displayContent: content,
    model
  })

  const createSystemMessage = (content: string): UiMessage => ({
    id: newId(),
    role: 'system',
    content,
    displayContent: content
  })

  // ── Generation ──

  const generateResponses = useCallback(
    async (baseMessages: UiMessage[]): Promise<void> => {
      const lastUser = [...baseMessages].reverse().find((m) => m.role === 'user')
      const imagePaths = lastUser?.images?.map((i) => i.path) ?? null
      const videoPaths = lastUser?.videos?.map((v) => v.path) ?? null

      const systemPrompt = resolveSystemPrompt({
        autoSystemPrompt,
        currentPromptContent: promptState.currentPromptContent,
        promptsByCategory: promptsByCategory(promptState),
        generationOutputType: config?.generation_output_type ?? 'video',
        hasImage: (imagePaths?.length ?? 0) > 0,
        hasVideo: (videoPaths?.length ?? 0) > 0
      })

      const requestMessages = messagesForRequest(baseMessages, systemPrompt, createSystemMessage)

      for (const model of chosenModels()) {
        if (useChatStore.getState().isCancelled) break

        const placeholder = createAssistantMessage('', model)
        chat.addMessage(placeholder)
        const messageIndex = useChatStore.getState().messages.length - 1

        const runId = newId()
        chat.setActiveRunId(runId)

        // `client.lastGenerationStats`: the Local
        // Enhancer is the only provider that reports timings, and they arrive
        // once, after the answer.
        let latest: UiMessage = placeholder
        const result = await runStreamingRequest({
          runId,
          provider,
          model,
          messages: requestMessages,
          imagePaths,
          videoPaths,
          isCancelled: () => useChatStore.getState().isCancelled,
          onUpdate: (view) => {
            latest = {
              ...latest,
              content: view.content,
              displayContent: view.displayContent,
              thinking: view.thinking
            }
            chat.replaceMessage(messageIndex, latest)
            scrollToBottom(false)
          },
          onStats: (stats) => {
            latest = { ...latest, generationStats: stats }
            chat.replaceMessage(messageIndex, latest)
          }
        })

        if (result.ok === false && !useChatStore.getState().isCancelled) {
          // One of the user's own files by its display name, never its opaque id; A catalogue one too.
          const name = localEnhancerCatalogNamesIn(
            localEnhancerOwnNamesIn(model, localEnhancerOwnModelsOf(useLocalEnhancerModelsStore.getState().view)),
            useLocalEnhancerStore.getState().catalog
          )
          const message = `Error with ${name}: ${result.error}`
          showSnackbar(message)
          reportSendError(message, placeholder.id)
        }
        chat.setActiveRunId(null)
      }
    },
    [autoSystemPrompt, chat, chosenModels, config, promptState, provider, reportSendError, scrollToBottom]
  )

  const runCoCreatorPipeline = useCallback(
    async (messageText: string, imagePaths: string[]): Promise<void> => {
      const model = chosenModels()[0]
      if (model === undefined) return

      const userMessage = createUserMessage(messageText)
      chat.addMessage(userMessage)
      chat.setDraft('')
      const runIdNumber = chat.setGenerating(true)
      scrollToBottom(true)

      const placeholder = createAssistantMessage(
        'Analyzing prompt and generating co-creator feedback...',
        `${model} (Co-Creator)`
      )
      chat.addMessage(placeholder)
      const messageIndex = useChatStore.getState().messages.length - 1

      const outputType = config?.generation_output_type ?? 'video'
      const mode = outputType === 'video' ? 'video' : outputType === 'image' ? 'image' : 'story'

      const runId = newId()
      chat.setActiveRunId(runId)
      try {
        const result = await window.api.providers.runPipeline({
          kind: 'coCreatorAnalyze',
          runId,
          provider,
          model,
          prompt: messageText,
          mode,
          imagePaths: imagePaths.length > 0 ? imagePaths : null
        })
        if (result.kind !== 'coCreatorAnalyze') return
        const entities = Array.isArray(result.beliefGraph['entities'])
          ? (result.beliefGraph['entities'] as unknown[]).length
          : 0
        chat.replaceMessage(messageIndex, {
          ...placeholder,
          content: `Prompt analyzed. Decomposed into ${entities} entities and ${result.clarifications.length} clarifications.`,
          displayContent: '',
          beliefGraphData: result.beliefGraph,
          clarificationsData: result.clarifications
        })
        await chat.autoSaveConversation()
        await history.loadConversations()
      } catch (cause) {
        const text = `Error: ${cause instanceof Error ? cause.message : String(cause)}`
        chat.replaceMessage(messageIndex, {
          ...placeholder,
          content: text,
          displayContent: text
        })
      } finally {
        chat.setActiveRunId(null)
        chat.setGenerating(false, runIdNumber)
      }
    },
    [chat, chosenModels, config, createUserMessage, history, provider, scrollToBottom]
  )

  /** `_sendMessage`. */
  const sendMessage = useCallback(
    async (options: SendOptions = {}): Promise<void> => {
      const state = useChatStore.getState()
      // The editor stays mounted, read-only, while a run is in flight, and Send
      // becomes Stop; this guard is what keeps a second send out.
      if (state.isGenerating) return

      const analyzeOnly = options.analyzeOnly === true
      const messageText = analyzeOnly
        ? state.uploadedFiles.length > 0 || state.uploadedVideos.length > 0
          ? 'Analyze'
          : ''
        : state.draft.trim()

      if (
        messageText.length === 0 &&
        state.uploadedFiles.length === 0 &&
        state.uploadedVideos.length === 0
      ) {
        return
      }

      // A real send clears the last failure; a refusal below puts its own back.
      setSendError(null)

      const models = chosenModels()
      if (models.length === 0) {
        refuseSend('Please select at least one model')
        return
      }

      if (state.coCreatorEnabled) {
        await runCoCreatorPipeline(
          messageText,
          state.uploadedFiles.map((f) => f.path)
        )
        return
      }

      // Pre-flight for the Local Enhancer: install
      // the runtime, then load the model, before a message is added — a
      // cancelled dialog must leave the composer exactly as it was.
      if (provider === LOCAL_ENHANCER_PROVIDER_ID) {
        const model = models[0]
        if (model === undefined) return
        if (!(await localEnhancer.ensureReady(model))) return
      }

      const userMessage = createUserMessage(messageText)
      chat.addMessage(userMessage)

      // Compatibility warning (only when Auto System Prompt is off).
      if (!autoSystemPrompt) {
        const types = typesForPrompt(promptState, promptState.currentPromptName)
        if (types.length > 0) {
          const warning = buildCompatibilityWarning({
            promptName: promptState.currentPromptName,
            types,
            hasImages: (userMessage.images?.length ?? 0) > 0,
            hasVideos: (userMessage.videos?.length ?? 0) > 0,
            hasText: messageText.length > 0
          })
          if (warning !== null) {
            chat.addMessage(createAssistantMessage(warning, '⚠ Warning'))
          }
        }
      }

      chat.setDraft('')
      const runIdNumber = chat.setGenerating(true)
      scrollToBottom(true)

      try {
        await generateResponses(useChatStore.getState().messages)
        await chat.autoSaveConversation()
        await history.loadConversations()
      } finally {
        chat.setGenerating(false, runIdNumber)
      }
    },
    [
      autoSystemPrompt,
      chat,
      chosenModels,
      createUserMessage,
      generateResponses,
      history,
      localEnhancer,
      promptState,
      provider,
      refuseSend,
      runCoCreatorPipeline,
      scrollToBottom
    ]
  )

  useEffect(() => {
    sendMessageRef.current = sendMessage
  })

  /** `_regenerateResponse`. */
  const regenerateResponse = async (index: number): Promise<void> => {
    setSendError(null)
    chat.deleteMessage(index)
    const runIdNumber = chat.setGenerating(true)
    try {
      await generateResponses(useChatStore.getState().messages)
      await chat.autoSaveConversation()
      await history.loadConversations()
    } finally {
      chat.setGenerating(false, runIdNumber)
    }
  }

  // Retry is the existing regenerate, offered while the failed answer is still there.
  const retryMessageId = sendError?.retryMessageId ?? null
  const retryIndex = retryMessageId === null ? -1 : chat.messages.findIndex((m) => m.id === retryMessageId)
  const canRetry = retryIndex >= 0 && !chat.isGenerating

  const threadActions: ThreadActions = {
    onDelete: (index) => chat.deleteMessage(index),
    onRegenerate: (index) => void regenerateResponse(index),
    onShowImage: setImagePreview,
    onShowVideo: setVideoPreview,
    onRefinedAndSent: (prompt) => {
      chat.setCoCreatorEnabled(false)
      chat.setDraft(prompt)
      void sendMessage()
    },
    onRefinedAndPopulated: (prompt) => {
      chat.setDraft(prompt)
      composerRef.current?.focus()
    }
  }

  return (
    // Drops are handled by the shell, which wraps the whole page body and
    // dispatches on the active tab; the composer
    // draws the drop target (page-drop.ts).
    <div className="relative flex h-full flex-col" data-testid="chat-screen">
      {localEnhancer.dialogs}
      <ChatHeader
        title={chat.currentChatTitle ?? 'New Chat'}
        onNewChat={(options) => {
          setSendError(null)
          chat.startNewChat(options)
        }}
      />
      {/* The stage: the thread, and the composer docked over it. */}
      <div className="relative flex min-h-0 flex-1 flex-col">
        <div
          ref={scrollRef}
          className="chat-scroll composer-clearance"
          data-testid="chat-messages"
          data-empty={chat.messages.length === 0 ? 'true' : undefined}
          onScroll={(event) => chat.setScrollTop(event.currentTarget.scrollTop)}
        >
          {chat.messages.length === 0 ? (
            <EmptyState
              icon={<ChatBubbleOutlineIcon size={28} />}
              title="Start a conversation"
              subtitle="Upload images and send a message to begin"
            />
          ) : (
            <ChatThread messages={chat.messages} isGenerating={chat.isGenerating} actions={threadActions} />
          )}
        </div>

        <ChatComposer
          editorRef={composerRef}
          onSend={(options) => void sendMessage(options)}
          sendError={sendError}
          onRetry={
            canRetry
              ? () => void regenerateResponse(retryIndex)
              : null
          }
          onDismissError={() => setSendError(null)}
          onOpenImage={setImagePreview}
          onOpenVideo={setVideoPreview}
        />
      </div>

      <ImagePreviewDialog attachment={imagePreview} onClose={() => setImagePreview(null)} />
      <VideoPreviewDialog attachment={videoPreview} onClose={() => setVideoPreview(null)} />
    </div>
  )
}
