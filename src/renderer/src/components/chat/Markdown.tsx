import { useEffect, useMemo, useState, type ReactNode } from 'react'
import ReactMarkdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { CheckIcon, CopyIcon } from '../icons'
import { Button } from '../ui/controls'

/**
 * Port of `_MarkdownWithCodeBlocks`.
 *
 * The original splits the text at fenced code blocks and renders each segment
 * separately so every code block gets its own copy button, rather than letting
 * the markdown renderer own them. That split is reproduced here because the
 * copy affordance and its "Copied" state are user-visible behavior.
 *
 * The look is Signal's in every design: `chat/thread.css` styles
 * the prose (`.chat-prose`) and the code block (`.chat-code`), coloured by the tokens. Every block of
 * prose carries `dir="auto"`, so a right-to-left paragraph reads right to left in a
 * left-to-right window and the reverse; code always stays left to right.
 */

const CODE_BLOCK_REGEX = /```(\w*)\n([\s\S]*?)```/g

type Segment =
  | { type: 'markdown'; content: string }
  | { type: 'codeBlock'; content: string; language: string | null }

export function splitByCodeBlocks(text: string): Segment[] {
  const segments: Segment[] = []
  let lastEnd = 0
  CODE_BLOCK_REGEX.lastIndex = 0

  let match: RegExpExecArray | null
  while ((match = CODE_BLOCK_REGEX.exec(text)) !== null) {
    if (match.index > lastEnd) {
      segments.push({ type: 'markdown', content: text.slice(lastEnd, match.index) })
    }
    const language = match[1] !== undefined && match[1].length > 0 ? match[1] : null
    segments.push({ type: 'codeBlock', content: match[2] ?? '', language })
    lastEnd = match.index + match[0].length
  }

  if (lastEnd < text.length) {
    segments.push({ type: 'markdown', content: text.slice(lastEnd) })
  }
  if (segments.length === 0) segments.push({ type: 'markdown', content: text })
  return segments
}

export function MarkdownWithCodeBlocks({
  data,
  compact = false,
  preserveLineBreaks = false
}: {
  data: string
  compact?: boolean
  /** Show every single newline as a line break: on for what the user typed, off for a model's markdown. */
  preserveLineBreaks?: boolean
}): React.JSX.Element {
  const segments = useMemo(() => splitByCodeBlocks(data), [data])

  if (segments.length === 1 && segments[0]!.type === 'markdown') {
    return <MarkdownBody data={data} compact={compact} preserveLineBreaks={preserveLineBreaks} />
  }

  return (
    <div className="chat-segments">
      {segments.map((segment, index) =>
        segment.type === 'codeBlock' ? (
          <CodeBlock key={index} code={segment.content} language={segment.language} />
        ) : segment.content.trim().length === 0 ? null : (
          <MarkdownBody
            key={index}
            data={segment.content.trim()}
            compact={compact}
            preserveLineBreaks={preserveLineBreaks}
          />
        )
      )}
    </div>
  )
}

// ─── JSON syntax colours ──────────────────────────────────────────────────

/** One run of JSON text and the syntax token that colours it (`null`: whitespace). */
export interface JsonToken {
  readonly text: string
  readonly kind: 'key' | 'string' | 'number' | 'keyword' | 'punct' | null
}

const JSON_TOKEN = /("(?:\\.|[^"\\])*")(\s*:)?|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|\b(true|false|null)\b|([{}[\],:])/g

/**
 * Splits JSON text into coloured runs (Signal colours JSON this way, `S ui.js:354`). Anything
 * the pattern does not recognise is kept as plain text, so the joined runs always equal the
 * input: nothing is parsed, dropped or reformatted.
 */
export function tokenizeJson(text: string): JsonToken[] {
  const tokens: JsonToken[] = []
  let last = 0
  JSON_TOKEN.lastIndex = 0
  let match: RegExpExecArray | null
  while ((match = JSON_TOKEN.exec(text)) !== null) {
    if (match.index > last) tokens.push({ text: text.slice(last, match.index), kind: null })
    if (match[1] !== undefined) {
      tokens.push({ text: match[1], kind: match[2] !== undefined ? 'key' : 'string' })
      if (match[2] !== undefined) {
        const colon = match[2]
        const spaces = colon.slice(0, -1)
        if (spaces.length > 0) tokens.push({ text: spaces, kind: null })
        tokens.push({ text: ':', kind: 'punct' })
      }
    } else if (match[3] !== undefined) {
      tokens.push({ text: match[3], kind: 'number' })
    } else if (match[4] !== undefined) {
      tokens.push({ text: match[4], kind: 'keyword' })
    } else {
      tokens.push({ text: match[0], kind: 'punct' })
    }
    last = match.index + match[0].length
  }
  if (last < text.length) tokens.push({ text: text.slice(last), kind: null })
  return tokens
}

/** JSON text with the design's syntax colours (`--syntax-*` tokens). */
function HighlightedJson({ text }: { text: string }): React.JSX.Element {
  const tokens = useMemo(() => tokenizeJson(text), [text])
  return (
    <>
      {tokens.map((token, index) =>
        token.kind === null ? (
          token.text
        ) : (
          <span key={index} className={`syn-${token.kind}`}>
            {token.text}
          </span>
        )
      )}
    </>
  )
}

const JSON_LANGUAGES = new Set(['json', 'jsonc', 'json5'])

// ─── prose ────────────────────────────────────────────────────────────────

/** Text blocks the user or a model wrote: each takes its own direction from its first strong character. */
const block =
  (Tag: 'p' | 'li' | 'h1' | 'h2' | 'h3' | 'h4' | 'h5' | 'h6' | 'blockquote' | 'th' | 'td') =>
  ({ children }: { children?: ReactNode }): React.JSX.Element => <Tag dir="auto">{children}</Tag>

/**
 * Hoisted to module scope on purpose.
 *
 * Defined inline, every entry would be a *new component type* on each render.
 * React compares element types by identity, so it would unmount and rebuild the
 * whole rendered subtree rather than update it — and `data` changes on every
 * streamed chunk, which made that happen once per token. The visible cost was a
 * text selection that could not survive a stream and a full DOM rebuild per
 * chunk. None of these depend on props, so a single shared map is enough.
 */
const MARKDOWN_COMPONENTS: Components = {
  h1: block('h1'),
  h2: block('h2'),
  h3: block('h3'),
  h4: block('h4'),
  h5: block('h5'),
  h6: block('h6'),
  p: block('p'),
  li: block('li'),
  blockquote: block('blockquote'),
  th: block('th'),
  td: block('td'),
  a: ({ children, href }) => (
    <button
      type="button"
      className="chat-link kit-focus"
      onClick={() => {
        // Every outbound link goes through MAIN, which validates the
        // scheme before handing it to the system browser.
        if (typeof href === 'string') void window.api.shell.openExternal(href)
      }}
    >
      {children}
    </button>
  ),
  // An indented code block, which the fence split does not see: code, so left to right.
  pre: ({ children }) => <pre dir="ltr">{children}</pre>,
  table: ({ children }) => (
    <div className="chat-table-wrap">
      <table>{children}</table>
    </div>
  ),
  img: () => null
}

/** The part of an mdast node `remarkSoftBreaks` reads. */
interface MdNode {
  type: string
  value?: string
  children?: MdNode[]
}

/**
 * Turns every single newline inside text into a line break (`<br>`).
 *
 * In markdown a lone newline is a soft break and reads as a space, so a message the user typed
 * on three lines showed as one. Code (fenced, indented and inline) is a different node type and
 * keeps its newlines on its own.
 */
export function remarkSoftBreaks() {
  return (tree: MdNode): void => {
    splitSoftBreaks(tree)
  }
}

function splitSoftBreaks(node: MdNode): void {
  if (node.children === undefined) return
  const next: MdNode[] = []
  for (const child of node.children) {
    if (child.type === 'text' && child.value !== undefined && child.value.includes('\n')) {
      child.value.split('\n').forEach((piece, index) => {
        if (index > 0) next.push({ type: 'break' })
        if (piece.length > 0) next.push({ type: 'text', value: piece })
      })
    } else {
      splitSoftBreaks(child)
      next.push(child)
    }
  }
  node.children = next
}

/** Stable identity, for the same reason as `MARKDOWN_COMPONENTS`. */
const REMARK_PLUGINS = [remarkGfm]
/** The plugins for text the user typed, whose single newlines are line breaks. */
const REMARK_PLUGINS_KEEP_LINES = [remarkGfm, remarkSoftBreaks]

function MarkdownBody({
  data,
  compact,
  preserveLineBreaks
}: {
  data: string
  compact: boolean
  preserveLineBreaks: boolean
}): React.JSX.Element {
  return (
    <div
      className="chat-prose selectable"
      data-compact={compact ? 'true' : undefined}
      dir="auto"
      data-testid="markdown-body"
    >
      <ReactMarkdown
        remarkPlugins={preserveLineBreaks ? REMARK_PLUGINS_KEEP_LINES : REMARK_PLUGINS}
        components={MARKDOWN_COMPONENTS}
      >
        {data}
      </ReactMarkdown>
    </div>
  )
}

/** How long the copy button says "Copied". */
const COPIED_MS = 2000

function CodeBlock({
  code,
  language
}: {
  code: string
  language: string | null
}): React.JSX.Element {
  const [copied, setCopied] = useState(false)
  const text = code.trimEnd()

  useEffect(() => {
    if (!copied) return
    const timer = window.setTimeout(() => setCopied(false), COPIED_MS)
    return () => window.clearTimeout(timer)
  }, [copied])

  return (
    <div className="chat-code" data-testid="code-block">
      <div className="chat-code-head">
        {language !== null ? (
          <span className="chat-code-lang" dir="ltr">
            {language}
          </span>
        ) : null}
        <span className="flex-1" />
        <Button
          variant="text"
          size="sm"
          className="chat-code-copy"
          data-testid="code-copy"
          data-copied={copied ? 'true' : undefined}
          onClick={() => {
            void navigator.clipboard.writeText(text)
            setCopied(true)
          }}
        >
          {copied ? <CheckIcon size={14} /> : <CopyIcon size={14} />}
          {copied ? 'Copied' : 'Copy'}
        </Button>
      </div>
      <pre className="chat-code-body selectable" dir="ltr">
        <code>{language !== null && JSON_LANGUAGES.has(language.toLowerCase()) ? <HighlightedJson text={text} /> : text}</code>
      </pre>
    </div>
  )
}
